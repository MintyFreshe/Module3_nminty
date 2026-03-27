from __future__ import annotations

from collections import deque
import time
from typing import Dict, List, Sequence, Set

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from sklearn.metrics.pairwise import cosine_similarity


WIKIPEDIA_API_URL = "https://en.wikipedia.org/w/api.php"
QUERY_PAGES = [
    "Artificial intelligence",
    "Machine learning",
    "Neural network",
]
MAX_PAGES = 80
RESULTS_CSV = "wikipedia_similarity_results.csv"
MAX_FEATURE_PAGE_FRACTION = 0.35

def fetch_links(page_title: str, session: requests.Session, limit: int = 500) -> Set[str]:
    """Fetch outgoing Wikipedia article links for a page."""
    collected_links: Set[str] = set()
    params = {
        "action": "query",
        "format": "json",
        "titles": page_title,
        "prop": "links",
        "plnamespace": 0,
        "pllimit": "max",
    }

    attempt = 0
    max_attempts = 5

    while True:
        attempt += 1
        response = session.get(WIKIPEDIA_API_URL, params=params, timeout=30)

        if response.status_code == 429:
            if attempt >= max_attempts:
                response.raise_for_status()
            retry_after = response.headers.get("Retry-After")
            sleep_seconds = float(retry_after) if retry_after else min(2**attempt, 20)
            time.sleep(sleep_seconds)
            continue

        response.raise_for_status()
        payload = response.json()

        pages = payload.get("query", {}).get("pages", {})
        for page_data in pages.values():
            for link in page_data.get("links", []):
                title = link.get("title")
                if title:
                    collected_links.add(title)
                    if len(collected_links) >= limit:
                        return collected_links

        if "continue" not in payload:
            break

        params.update(payload["continue"])
        attempt = 0
        time.sleep(0.2)

    return collected_links


def expand_dataset(
    query_pages: Sequence[str],
    session: requests.Session,
    max_pages: int = MAX_PAGES,
    per_page_link_cap: int = 120,
) -> Dict[str, Set[str]]:
    """
    Build a network of related pages using BFS over outgoing links.

    Query pages are always included. Linked pages are added until max_pages is reached.
    """
    page_links: Dict[str, Set[str]] = {}
    discovered: Set[str] = set(query_pages)
    queue = deque(query_pages)

    while queue and len(discovered) < max_pages:
        current_page = queue.popleft()

        if current_page not in page_links:
            links = fetch_links(current_page, session=session, limit=per_page_link_cap)
            page_links[current_page] = links
            time.sleep(0.15)

        for linked_page in sorted(page_links[current_page]):
            if linked_page not in discovered:
                discovered.add(linked_page)
                queue.append(linked_page)
                if len(discovered) >= max_pages:
                    break

    for page in list(discovered):
        if page not in page_links:
            page_links[page] = fetch_links(page, session=session, limit=per_page_link_cap)
            time.sleep(0.15)

    return page_links


def build_feature_matrix(page_links: Dict[str, Set[str]]) -> pd.DataFrame:
    """Represent each page as a binary vector of outgoing links within the dataset."""
    dataset_pages = sorted(page_links)
    feature_rows = []

    for page in dataset_pages:
        linked_pages = page_links[page]
        row = {candidate_page: int(candidate_page in linked_pages) for candidate_page in dataset_pages}
        feature_rows.append(row)

    feature_matrix = pd.DataFrame(feature_rows, index=dataset_pages)
    feature_matrix.index.name = "page"
    return feature_matrix


def filter_common_links(
    feature_matrix: pd.DataFrame,
    max_feature_page_fraction: float = MAX_FEATURE_PAGE_FRACTION,
) -> pd.DataFrame:
    """
    Remove overly common link features that appear on too many pages.

    This reduces score inflation from broad hub pages that are linked almost everywhere
    in the sampled network.
    """
    if feature_matrix.empty:
        return feature_matrix

    page_count = len(feature_matrix.index)
    max_pages_per_feature = max(1, int(np.floor(page_count * max_feature_page_fraction)))
    feature_counts = feature_matrix.sum(axis=0)
    kept_columns = feature_counts[feature_counts <= max_pages_per_feature].index

    filtered_matrix = feature_matrix.loc[:, kept_columns]
    filtered_matrix.index.name = feature_matrix.index.name
    return filtered_matrix


def compute_similarity(
    feature_matrix: pd.DataFrame,
    query_pages: Sequence[str],
    top_n: int = 10,
) -> pd.DataFrame:
    """Compute cosine similarity and return ranked results for each query page."""
    similarity_values = cosine_similarity(feature_matrix.values)
    similarity_df = pd.DataFrame(
        similarity_values,
        index=feature_matrix.index,
        columns=feature_matrix.index,
    )

    results: List[dict] = []
    for query_page in query_pages:
        ranked = (
            similarity_df.loc[query_page]
            .drop(labels=[query_page], errors="ignore")
            .sort_values(ascending=False)
            .head(top_n)
        )
        for rank, (page, score) in enumerate(ranked.items(), start=1):
            shared_feature_count = int(
                np.logical_and(
                    feature_matrix.loc[query_page].to_numpy(dtype=bool),
                    feature_matrix.loc[page].to_numpy(dtype=bool),
                ).sum()
            )
            results.append(
                {
                    "query_page": query_page,
                    "rank": rank,
                    "similar_page": page,
                    "similarity_score": round(float(score), 6),
                    "shared_link_count": shared_feature_count,
                }
            )

    return pd.DataFrame(results)


def print_sample_links(page_links: Dict[str, Set[str]], sample_size: int = 5) -> None:
    """Print a small sample of outgoing links for quick validation."""
    for page in QUERY_PAGES:
        links = sorted(page_links.get(page, set()))
        sample = links[:sample_size]
        print(f"\nSample links for '{page}' ({len(links)} total):")
        for link in sample:
            print(f"  - {link}")


def print_results_table(results_df: pd.DataFrame) -> None:
    """Print the ranked similarity output grouped by query page."""
    for query_page, group in results_df.groupby("query_page", sort=False):
        print(f"\nTop similar pages for '{query_page}':")
        print(group[["rank", "similar_page", "similarity_score", "shared_link_count"]].to_string(index=False))


def make_chart_filename(query_page: str) -> str:
    """Create a safe filename for a query-page bar chart."""
    safe_name = query_page.lower().replace(" ", "_")
    return f"{safe_name}_similarity_bar_chart.png"


def create_bar_charts(results_df: pd.DataFrame) -> None:
    """Save one bar chart per query page using the top-10 similarity results."""
    for query_page, group in results_df.groupby("query_page", sort=False):
        chart_data = group.sort_values("similarity_score", ascending=True)
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(chart_data["similar_page"], chart_data["similarity_score"], color="#4C78A8")
        ax.set_title(f"Top 10 Similar Pages to {query_page}")
        ax.set_xlabel("Cosine Similarity")
        ax.set_ylabel("Wikipedia Page")
        ax.set_xlim(0, max(1.0, chart_data["similarity_score"].max() + 0.05))

        for index, value in enumerate(chart_data["similarity_score"]):
            ax.text(value + 0.01, index, f"{value:.3f}", va="center", fontsize=9)

        fig.tight_layout()
        chart_filename = make_chart_filename(query_page)
        fig.savefig(chart_filename, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved bar chart to '{chart_filename}'.")


def main() -> None:
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": (
                "WikipediaSimilarityProject/1.0 "
                "(educational project for AI-related page analysis)"
            )
        }
    )

    print("Fetching and expanding Wikipedia page network...")
    page_links = expand_dataset(QUERY_PAGES, session=session, max_pages=MAX_PAGES)

    print(f"Collected {len(page_links)} pages.")
    print_sample_links(page_links)

    raw_feature_matrix = build_feature_matrix(page_links)
    print(f"\nRaw feature matrix shape: {raw_feature_matrix.shape}")

    feature_matrix = filter_common_links(raw_feature_matrix)
    print(f"Filtered feature matrix shape: {feature_matrix.shape}")
    print(
        "Common-link filter removed features appearing in more than "
        f"{MAX_FEATURE_PAGE_FRACTION:.0%} of dataset pages."
    )

    results_df = compute_similarity(feature_matrix, QUERY_PAGES, top_n=10)
    print_results_table(results_df)

    results_df.to_csv(RESULTS_CSV, index=False)
    print(f"\nSaved similarity rankings to '{RESULTS_CSV}'.")
    create_bar_charts(results_df)


if __name__ == "__main__":
    main()
