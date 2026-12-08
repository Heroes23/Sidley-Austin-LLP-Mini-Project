# Terraform standup — quota-safe Azure Databricks

Use this path instead of clicking default sizes in the Azure Portal. Portal defaults often request more **vCPU** than a trial subscription allows. The Databricks **workspace** is cheap on quota; the **cluster VMs** are what blow it.

This page is markdown-only: copy the HCL into files on your machine, then `terraform apply`. No `.tf` files ship in this repo.

Back to the project: [Project.md](Project.md).

---

## What is Terraform? (beginner)

Terraform is a tool that turns a **desired-state** description (HCL files) into real cloud resources. You do not click Create Resource by hand for the workspace. You declare what should exist; Terraform creates, updates, or deletes until reality matches the files.

![What is Terraform](images/terraform_what_is.jpg)

| Idea | Meaning |
|:-----|:--------|
| Desired state | `.tf` files that say “I want a resource group + Premium Databricks workspace” |
| Plan | Dry run: show create / change / destroy **without** doing it |
| Apply | Execute the plan |
| Destroy | Tear everything in this config down (stop paying) |
| State | Local `terraform.tfstate` file Terraform uses to remember what it created |

![Plan vs Apply vs Destroy](images/terraform_plan_apply.jpg)

**ponytail:** This guide only creates the **resource group + workspace** with Terraform. You create the cluster in the Databricks UI with the exact small SKU below. Wiring the Databricks provider + tokens for first-timers fails more often than it helps.

---

## Prerequisites

1. [Install Terraform](https://developer.hashicorp.com/terraform/install) (`terraform version` works).
2. [Azure CLI](https://learn.microsoft.com/en-us/cli/azure/install-azure-cli) installed.
3. Log in and pick the subscription you will use:

```bash
az login
az account show          # confirm the right subscription
# az account set --subscription "<name-or-id>"   # if wrong
```

4. Your identity needs rights to create a resource group and a Databricks workspace (Contributor on the subscription, or equivalent scoped role).

---

## Quota check first (do this before apply)

Workspace create rarely fails on quota. **Cluster start** fails when the region’s VM family has no free vCPU.

![Wrong vs right quota path](images/terraform_quota_safe.jpg)

1. Azure Portal → **Subscriptions** → your subscription → **Usage + quotas**.
2. Set **Region** to the same value you will put in `var.location` (default `eastus`).
3. Search:
   - `Standard DS Family vCPUs` (used by `Standard_DS3_v2`)
   - and/or `Standard FSv2 Family vCPUs` (if you later use `Standard_F2s_v2`)
4. Targets:
   - **≥ 4** vCPU free → single-node path (this guide’s default)
   - **≥ 6** vCPU free → driver + ≥2 small workers for `TorchDistributor(local_mode=False)`
5. If short: **Request increase**, or change `location` to a region with headroom, or stay on single-node + `local_mode=True` for Phase B (document that in your write-up).

---

## Copy-paste layout

```bash
mkdir sidley-tf && cd sidley-tf
```

Create four files from the blocks below: `providers.tf`, `variables.tf`, `main.tf`, `outputs.tf`.

### `providers.tf`

```hcl
terraform {
  required_version = ">= 1.5.0"
  required_providers {
    azurerm = {
      source  = "hashicorp/azurerm"
      version = "~> 3.100"
    }
  }
}

provider "azurerm" {
  features {}
}
```

### `variables.tf`

```hcl
variable "prefix" {
  type        = string
  description = "Short name prefix for RG + workspace (letters/numbers only)."
  default     = "sidley"
}

variable "location" {
  type        = string
  description = "Azure region. Change if eastus DS-family quota is exhausted."
  default     = "eastus"
}
```

### `main.tf`

```hcl
resource "azurerm_resource_group" "rg" {
  name     = "${var.prefix}-databricks-rg"
  location = var.location
}

resource "azurerm_databricks_workspace" "ws" {
  name                = "${var.prefix}-dbx"
  resource_group_name = azurerm_resource_group.rg.name
  location            = azurerm_resource_group.rg.location
  sku                 = "premium" # Unity Catalog + Model Serving
}
```

### `outputs.tf`

```hcl
output "resource_group" {
  value = azurerm_resource_group.rg.name
}

output "databricks_workspace_url" {
  value = "https://${azurerm_databricks_workspace.ws.workspace_url}"
}

output "databricks_workspace_id" {
  value = azurerm_databricks_workspace.ws.workspace_id
}
```

---

## Commands

```bash
terraform init
terraform plan
terraform apply          # type yes
terraform output databricks_workspace_url
```

Open the URL → sign in with Azure AD.

When the project is done (Serving stopped, notebooks exported):

```bash
terraform destroy        # type yes — deletes RG + workspace
```

Do not commit `terraform.tfstate` or `.terraform/` to a public repo (may contain IDs / sensitive attrs).

---

## Cluster recipe (UI — quota-safe)

After the workspace opens: **Compute → Create compute** (classic cluster, **not** serverless).

| Setting | Value |
|:--------|:------|
| Policy | Unrestricted / personal compute (whatever your account allows) |
| Databricks Runtime | **ML** (includes Spark, MLflow, PyTorch) — pick a current LTS ML runtime |
| Node type | **`Standard_DS3_v2`** (4 vCPU) |
| Mode | **Single node** (driver only) |
| Workers | 0 (single node) |
| GPU | Off |
| Auto-termination | **30 minutes** |

Sanity check in a notebook attached to that cluster:

```python
spark.range(10).count()
import mlflow, torch
print(mlflow.__version__, torch.__version__)
```

### Multi-worker only if quota allows

`TorchDistributor(local_mode=False)` wants a real multi-node cluster (driver + ≥2 workers). That needs enough **family** vCPU for every node.

Example that often fits a modest quota bump: driver + 2× `Standard_F2s_v2` (2 vCPU each) ≈ 6 vCPU total — only if Usage + quotas shows room.

If free vCPU **&lt; 6**: keep single-node and run Phase B with:

```python
TorchDistributor(num_processes=2, local_mode=True, use_gpu=False).run(train_fn)
```

Say so in the design note. Interviewer expects the honest quota trade-off, not a failed cluster start.

---

## Quota troubleshooting

| Symptom | Likely cause | Fix |
|:--------|:-------------|:----|
| `QuotaExceeded` / `OperationNotAllowed` on cluster start | Not enough DS / FSv2 family vCPU in region | Single-node `Standard_DS3_v2`, smaller SKU, other `location`, or request quota |
| `SkuNotAvailable` | SKU missing in that region | Change node type or `var.location` |
| Workspace applies OK, cluster fails | Expected — workspace ≠ VM quota | Fix cluster SKU / worker count, not Terraform workspace |
| Serverless / “SQL warehouse” errors | Wrong compute type for this project | Use **classic** all-purpose / ML cluster as above |
| Phase B DDP won’t start on one node | `local_mode=False` needs workers | Use `local_mode=True` or get quota for ≥2 workers |

Official workspace create docs (portal context): [Create an Azure Databricks workspace](https://learn.microsoft.com/en-us/azure/databricks/getting-started/).

---

## Cost control

- Cluster auto-termination = 30 min (set above).
- Stop / delete the **Model Serving** endpoint when Phase C is done.
- `terraform destroy` when you are finished with the take-home.
- No GPU nodes. No oversized worker fleets.
