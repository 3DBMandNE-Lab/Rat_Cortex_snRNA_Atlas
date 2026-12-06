"""Data root for the pipeline. Every script reads and writes below ROOT, in the same subfolders as the original run:
catalog/ (sample manifests), data/ (downloads), h5ad/ and h5ad_mapped/ (per-sample AnnData), ref/ (gene tables, orthologs, mouse taxonomy),
reference/ (atlas and models), figures/. Set RAT_ATLAS_ROOT to choose it; the default is ./work next to the repository."""
import os
ROOT = os.environ.get('RAT_ATLAS_ROOT', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'work'))
