# Adult rat cortex single-nucleus reference atlas

Code that builds the adult rat cortex single-nucleus reference atlas: 145,128 nuclei from nine public datasets, annotated into 22 subclasses, with a trained scANVI model for mapping new rat cortex data.

- **Atlas and model:** https://doi.org/10.5281/zenodo.24889351
- **Built for:** Töykkälä et al. (2026), *Flexible cortical probes alter neuronal nuclear shape and leave a persistent glial signature*. The study's plotting code is in [3DBMandNE-Lab/Flexible_Probe_Nuclear_Shape](https://github.com/3DBMandNE-Lab/Flexible_Probe_Nuclear_Shape).

You do not need this repository to use the atlas. Download it from Zenodo; the Zenodo README shows how to map new data onto it. This repository documents how the atlas was made and lets it be rebuilt.

## The atlas at a glance

The 22 subclasses form separate populations, and nuclei from all nine studies mix within each of them.

![Atlas UMAP by subclass and by source study](figures/K_umap_subclass_study.png)

## Map your own data

[`notebooks/map_your_data.ipynb`](notebooks/map_your_data.ipynb) labels rat cortex single-nucleus data with the atlas subclasses. It downloads the atlas and its scANVI model from Zenodo, harmonises gene IDs, maps the query by scArches surgery and reports, for every nucleus, the transferred label, its agreement with the 30 nearest atlas nuclei and its distance from the atlas (novelty). The worked example maps 4,000 nuclei of the implant study and compares the result with the published labels; it runs in under a minute on a laptop once the files are downloaded (about 2.7 GB). Set `RAT_ATLAS_DATA` to keep the downloads elsewhere than `data/`. Running it needs `jupyterlab` in addition to `environment.yml` (`conda install -c conda-forge jupyterlab`).

## Pipeline

Scripts in `pipeline/` run in numbered order. Every script reads and writes below one data root, which is `./work` by default; set `RAT_ATLAS_ROOT` to change it (see `pipeline/config.py`).

| Step | Script | What it does | Writes |
|---|---|---|---|
| 1 | `01_sra_runinfo.py` | Searches SRA for candidate rat cortex single-nucleus studies (catalogue search) | `catalog/sra_runinfo.csv` |
| 2 | `02_build_manifest.py` | Selects control samples per GEO series by rules on sample title and characteristics (listed in the script) | `catalog/control_samples.tsv`, `catalog/download_urls.tsv` |
| 3 | `03_download.py` | Downloads the processed count files of the selected samples from GEO | `data/` |
| 4 | `04_to_h5ad.py` | Converts each sample (10x, Parse, Multiome formats) to a raw-count AnnData | `h5ad/` |
| 5 | `05_harmonize_genes.py` | Detects each sample's Ensembl release and maps genes to mRatBN7.2 / Ensembl 113 IDs | `h5ad_mapped/` |
| 6 | `06_qc_assemble.py` | Uniform per-nucleus QC, Scrublet scores, assembly on the shared gene set | `reference/rat_cortex_adult_sn_counts.h5ad` |
| 7 | `07_train_scvi_solo.py` | scVI integration (4,000 genes, sample as batch, 30 latent dimensions) and SOLO doublet calling per sample | `reference/rat_cortex_adult_sn_counts_solo.h5ad`, `…_scvi.h5ad` |
| 8 | `08_finish_clustering.py` | Leiden clustering and doublet review by cluster | `reference/rat_cortex_adult_sn_scvi.h5ad` |
| 9 | `09_ambient_check.py` | Oligodendrocyte ambient RNA in neuronal nuclei | `reference/ambient_fracs.tsv.gz` |
| 10 | `10_clean_retrain.py` | Removes low-quality and non-cortical clusters, retrains scVI | `reference/rat_cortex_adult_sn_clean.h5ad` |
| 11 | `11_label_transfer.py` | Transfers labels from the Allen mouse cortex taxonomy through one-to-one orthologs (joint scVI/scANVI) | `reference/rat_cortex_adult_sn_clean_labeled_v2.h5ad`, cluster consensus tables |
| 12 | `12_final_reference.py` | Cluster-consensus labels, final rat-only scVI/scANVI model | `reference/FINAL_rat_cortex_adult_sn_reference.h5ad`, `reference/FINAL_scanvi_rat_cortex/` |
| 13 | `13_map_query.py` | Maps a query dataset onto the atlas (scANVI surgery) | `<out>_mapped.h5ad` |
| 14 | `14_figures_reference.py` | Robustness figures for the atlas | `figures/` (A–F) |
| 15 | `15_atlas_overview.py` | Overview: UMAP by subclass and by source study, markers on the UMAP, marker dot plot | `figures/` (G–K) |

`ncbi.py` and `parse_soft.py` are helpers for steps 1–2.

### Running

```bash
conda env create -f environment.yml && conda activate ratatlas
export RAT_ATLAS_ROOT=/path/to/work
mkdir -p $RAT_ATLAS_ROOT/ref $RAT_ATLAS_ROOT/catalog
cp resources/* $RAT_ATLAS_ROOT/ref/

# step 2 reads one GEO SOFT text file per series from catalog/geo_soft/<GSE>.txt
cd $RAT_ATLAS_ROOT/catalog && python /path/to/repo/pipeline/02_build_manifest.py && cd -
python pipeline/03_download.py
python pipeline/04_to_h5ad.py
python pipeline/05_harmonize_genes.py
python pipeline/06_qc_assemble.py
python pipeline/07_train_scvi_solo.py
python pipeline/08_finish_clustering.py
python pipeline/09_ambient_check.py
python pipeline/10_clean_retrain.py
python pipeline/11_label_transfer.py subclass_label class_label donor_id
python pipeline/12_final_reference.py
python pipeline/13_map_query.py my_query.h5ad out/my_query sample   # query, output prefix, batch column
```

Steps 7, 11 and 12 train neural networks. scvi-tools uses a GPU or Apple MPS if available; training is seeded (`scvi.settings.seed = 0`), but results can differ slightly across hardware.

### External inputs

Not produced by the pipeline:

- **GEO SOFT files** for each series, as `catalog/geo_soft/<GSE>.txt`. They are public and are fetched from GEO for each accession in `02_build_manifest.py`.
- **Ensembl rat gene tables** for releases 104, 105, 113 and 116 (`resources/genes_*.tsv`: gene ID, symbol, biotype, chromosome).
- **Gene ID crosswalks** from Ensembl 104 and 116 to 113 (`resources/crosswalk_Ens*_to_Ens113.tsv`). These are written by `05_harmonize_genes.py` and included so that the notebook runs without the pipeline.
- **Rat–mouse one-to-one orthologs** (`resources/rat_mouse_1to1.tsv`), derived from the MGI homology report `HOM_AllOrganism.rpt`.
- **The Allen mouse isocortex and hippocampal formation 10x dataset** (Yao et al., 2021) as an AnnData at `ref/mouse_CTXHPF/Yao2021_CTX_HPF_10x.h5ad`, with `obs` columns `subclass_label`, `class_label` and `donor_id`.

## Records of the run

`metadata/` keeps the records of the run that produced the deposited atlas:

- `control_samples.tsv` and `download_urls.tsv`: the samples selected and the files downloaded.
- `qc_report.tsv`: nuclei per sample before and after QC.
- `gene_mapping_report.tsv`: Ensembl release detected per sample and genes mapped.
- `doublet_by_cluster.tsv`: doublet review by cluster.
- `cluster_consensus_v2_leiden_r1.0.tsv`: label consensus per cluster used for the final subclasses.

From 176,833 nuclei after QC, SOLO removed 20,635 doublets and cluster review removed 11,070 nuclei: low-quality nuclei (7,062), striatal medium spiny neuron contamination (2,837), mixed astrocyte/oligodendrocyte profiles (724) and hippocampal-like contamination (447). That leaves 145,128. The final model agrees with its own labels for 98.6% of nuclei.

## Source datasets

GSE267559, GSE213978, GSE268359, GSE292745, GSE262970, GSE253672, GSE346845, GSE303115, GSE253358. Region, age, chemistry and nuclei per dataset are listed in the Zenodo record. Please cite the studies that generated them when using the atlas.

## Citation

Cite the atlas record (https://doi.org/10.5281/zenodo.24889351), the article (Töykkälä et al., 2026; reference to be added on publication), and, for the labels, Yao, Z. et al. A taxonomy of transcriptomic cell types across the isocortex and hippocampal formation. *Cell* 184, 3222–3241 (2021).

## Licence

Code: MIT (`LICENSE`). The atlas on Zenodo: CC BY 4.0.
