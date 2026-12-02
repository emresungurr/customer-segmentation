"""Entry point for the customer segmentation analysis pipeline."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from src.data_processing import prepare_data
from src.exploratory_analysis import run_eda
from src.rfm_analysis import calculate_rfm
from src.segmentation import segment_customers
from src.statistical_analysis import run_statistical_analysis
from src.clustering import run_clustering
from src.visualization import save_figures

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export-db', action='store_true', help='Export orders to PostgreSQL.')
    parser.add_argument('--show', action='store_true', help='Display charts after saving.')
    args = parser.parse_args()

    data = prepare_data(ROOT / 'data')
    customer_metrics = run_eda(data)
    rfm = calculate_rfm(data)
    rfm, segment_summary = segment_customers(rfm)
    run_statistical_analysis(data, rfm, customer_metrics)
    rfm, cluster_summary, clustering_results = run_clustering(rfm)
    saved_paths = save_figures(ROOT / 'charts')

    if args.export_db:
        from src.database import export_to_postgresql
        export_to_postgresql(data)

    print('\n===== ANALYSIS COMPLETE =====')
    print(f'Orders: {len(data)}')
    print(f'Customers: {len(rfm)}')
    print(f'Total Payment: {data["total_payment"].sum():.2f}')
    print(f'Charts Saved: {len(saved_paths)}')

    if args.show:
        plt.show()
    else:
        plt.close('all')


if __name__ == '__main__':
    main()
