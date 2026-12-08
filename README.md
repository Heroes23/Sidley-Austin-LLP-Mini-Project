# Sidley Austin LLP — Mini Project

## Litigation Analytics on Azure Databricks

**Audience:** Mid–senior ML / data / AI engineering candidates  
**Timebox:** ~1 week part-time take-home  
**Firm framing (hypothetical):** Sidley Knowledge Management / Litigation Analytics wants a **research triage** model: given neutral case facts, estimate whether the **first party (petitioner)** wins. Output is a score for analysts — **not legal advice**, not a substitute for counsel.

Public SCOTUS data only. No Sidley matters, no client documents, no confidential filings.

![End-to-end architecture](images/architecture.jpg)

---

## Goals

1. Stand up an **Azure Databricks** workspace and ML Runtime cluster (first-timers OK — follow standup below).
2. **Phase A:** Ingest + EDA + **Spark MLlib** baseline on PySpark; log metrics to **MLflow**.
3. **Phase B:** Train a **custom PyTorch** text classifier and **parallelize** with `TorchDistributor` on the cluster.
4. **Phase C:** **Register** the best model and **serve** it via **Databricks Model Serving** (MLflow-backed); call the REST endpoint.

## Non-goals

- Production VPC, private link, or firm SSO hardening.
- Real Sidley / client data.
- Huge LLMs or GPU fleets (CPU + tiny model is enough).
- Perfect SOTA accuracy — path quality > leaderboard chase.

---

## Dataset (pinned)

| Field | Value |
|:------|:------|
| Source | Kaggle [`deepcontractor/supreme-court-judgment-prediction`](https://www.kaggle.com/datasets/deepcontractor/supreme-court-judgment-prediction) |
| Domain | U.S. Supreme Court cases (~1955–2021), JUSTICE-style |
| Label | `first_party_winner` — binary (`True` / `False`) |
| Text | `facts` (primary); also use `term`, `issue_area`, etc. as useful |

**Load options**

- In-cluster: `kagglehub.dataset_download("deepcontractor/supreme-court-judgment-prediction")` with Kaggle creds in **Databricks secrets**.
- Or download locally → upload CSV to a **Unity Catalog Volume** / DBFS → `spark.read.csv(...)`.

Drop rows with null `facts` or null label before train.

---

## Azure Databricks standup (first time)

**Recommended:** provision the workspace with Terraform (quota-safe defaults). Portal “default” cluster sizes are what usually trip trial **vCPU quotas**, even when you avoid serverless.

→ Full beginner guide + copy-paste HCL: **[Terraform.md](Terraform.md)**

Quota rule of thumb: check **Subscriptions → Usage + quotas** for your region *before* starting a cluster. Single-node `Standard_DS3_v2` needs ~4 DS-family vCPU. Multi-worker `TorchDistributor(local_mode=False)` needs more — if you are under ~6 free vCPU, stay single-node and use `local_mode=True` (document that choice).

![Databricks standup flow](images/databricks_standup.jpg)

### After the workspace exists (Terraform or portal)

1. Open the workspace URL → sign in with Azure AD.
2. **Unity Catalog:** create a catalog + schema for this project (e.g. `sidley_demo.litigation`). If UC blocked in your trial, note workspace Model Registry as fallback in your write-up.
3. **Compute → Create cluster** (classic, not serverless) using the [quota-safe recipe](Terraform.md#cluster-recipe-ui--quota-safe):
   - Databricks **Runtime ML** (Spark, MLflow, PyTorch).
   - Default: **single node**, **`Standard_DS3_v2`**, auto-termination **30 min**, no GPU.
   - Prefer **driver + ≥2 workers** only when Usage + quotas shows enough family vCPU for `TorchDistributor(local_mode=False)`. Otherwise single-node + `local_mode=True` is acceptable — say so in the write-up.
4. **Create notebook** (Python) → attach cluster.
5. **Auth / secrets (if using Kaggle in-cluster)**
   - User Settings → generate PAT if you use CLI/API later.
   - `databricks secrets create-scope kaggle` then put `username` / `key` (or use UI). Read with `dbutils.secrets.get`.
6. **Sanity check:** run `spark.range(10).count()` and `import mlflow, torch; print(mlflow.__version__, torch.__version__)`.

### Portal fallback (if you skip Terraform)

Official walkthrough: [Create an Azure Databricks workspace](https://learn.microsoft.com/en-us/azure/databricks/getting-started/).

1. Azure Portal → Create resource → **Azure Databricks** → **Premium**, region with Model Serving + free DS-family quota.
2. Same cluster SKU as above — do **not** accept a large multi-worker default if quota is tight.
3. Continue from “After the workspace exists”.

Stuck on portal IAM? Workspace Contributor on the Databricks resource + ability to create clusters is enough for this mini project.

---

## Phase A — PySpark development + Spark MLlib baseline

**Required**

1. Read dataset into a Spark DataFrame; cast label to numeric (`1.0` / `0.0`).
2. EDA with Spark SQL / DataFrame API:
   - class balance on `first_party_winner`
   - counts by `issue_area`
   - distribution of `length(facts)`
3. Stratified train/val split on label (approx OK via layering or two-step sample).
4. **Spark MLlib pipeline** (mandatory — not sklearn-only):
   - Tokenizer → HashingTF or TF-IDF → `LogisticRegression` (binary)
   - Optional: StringIndexer on `issue_area` + VectorAssembler into the same LR
5. Evaluate holdout: **accuracy, F1, AUROC**.
6. Log params, metrics, and the Spark/MLlib model (or PipelineModel) to **MLflow** in the Databricks experiment tracking UI.

**Done when:** MLflow run exists with metrics + a loadable baseline artifact.

---

## Phase B — Custom PyTorch model + cluster parallelization

Build a **small** PyTorch classifier on tokenized `facts` (EmbeddingBag + linear head, or a tiny Transformer encoder — keep it laptop/cluster-cheap).

**Parallelize with Databricks `TorchDistributor`** (DDP under the hood):

```python
from pyspark.ml.torch.distributor import TorchDistributor

def train_fn():
    # init process group / DDP as needed inside
    # train loop; rank 0 only: mlflow.log_* + mlflow.pytorch.log_model(...)
    ...

# Multi-worker cluster (needs driver + ≥2 workers and enough vCPU quota):
TorchDistributor(num_processes=2, local_mode=False, use_gpu=False).run(train_fn)

# Single-node / tight quota (document this in the design note):
# TorchDistributor(num_processes=2, local_mode=True, use_gpu=False).run(train_fn)
```

![PyTorch TorchDistributor parallel training](images/pytorch_parallel.jpg)

**Required**

- Same holdout definition as Phase A (document the split seed / filter).
- Rank **0** logs params, metrics, and `mlflow.pytorch.log_model(...)`.
- Short comparison table: Phase A vs Phase B (metrics + cost/complexity).

**Done when:** Distributed run completes on ≥2 processes and a PyTorch flavor model is in MLflow.

---

## Phase C — MLflow registry + Model Serving

1. Register the **best** model (A or B) to Unity Catalog: `catalog.schema.scotus_first_party_winner` (or workspace registry if UC unavailable).
2. Set a model **signature** + **input example** (raw facts string or the feature vector your pyfunc expects — be consistent).
3. **Serving → Create endpoint** → point at registered model version → **CPU / Small** is enough.
4. Invoke with 2–3 sample fact paragraphs; record prediction + latency.
5. Paste sample invoke (Python SDK or `curl`) into your design note.

**Done when:** External HTTP call returns a score without attaching a training cluster.

---

## Deliverables

| # | Artifact |
|:--|:---------|
| 1 | Databricks notebook(s) or exported `.py` / `.ipynb` |
| 2 | MLflow experiment link(s) — baseline + PyTorch runs |
| 3 | Registered model name + version |
| 4 | Serving endpoint name + sample request/response |
| 5 | ≤1 page design note: architecture diagram reference, metric table, ethics (not legal advice; bias by `term` / `issue_area`; failure modes) |

---

## Evaluation rubric (interviewer)

| Criterion | Weak | Strong |
|:----------|:-----|:-------|
| Databricks standup | Can’t run Spark | Cluster + notebook + secrets/data path documented |
| Phase A | Pandas-only “Spark” | Real Spark DF + MLlib pipeline + MLflow metrics |
| Phase B | Single-process script only | `TorchDistributor` multi-process (multi-worker or documented `local_mode=True` under quota); rank-0 MLflow PyTorch log |
| Phase C | Model file on disk only | Registered + Serving endpoint returns predictions |
| Judgment | Chases accuracy only | Compares A vs B; names bias / “not legal advice” |

---

## Hints

<details>
<summary>Hint — stratified-ish split in Spark</summary>

Add a random column, window by label, or sample each class to target fractions then union. Log the seed. Exact `sklearn.model_selection` stratification after `.toPandas()` is OK **for the tiny PyTorch path**, but Phase A baseline must still train in MLlib on Spark.

</details>

<details>
<summary>Hint — class imbalance</summary>

Check positive rate before trusting accuracy. Prefer F1 / AUROC. Class weights in LR or sampler in PyTorch if skewed.

</details>

<details>
<summary>Hint — TorchDistributor + MLflow</summary>

Only **rank 0** should `start_run` / `log_model` (or use `mlflow.pytorch.autolog` carefully). Set `MASTER_ADDR`/`RANK` handled by distributor — don’t fight it. Start with `local_mode=True`, then flip to `False` on multi-worker.

</details>

<details>
<summary>Hint — Serving signature</summary>

If you log a raw `nn.Module`, wrap with `mlflow.pyfunc.PythonModel` that tokenizes `facts` text the same way as training. Mismatch tokenizer at serve time = silent garbage scores.

</details>

<details>
<summary>Hint — cost control</summary>

Auto-terminate cluster; stop Serving endpoint when done; don’t leave GPU nodes idle overnight.

</details>
