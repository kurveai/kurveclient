# Kurve examples

Start with [Orders in Google Colab](https://colab.research.google.com/github/kurveai/kurveclient/blob/main/examples/demo.ipynb) for a quick prediction. Each row pairs an executable Python script with a notebook containing the same analysis. All examples call `kurveclient.login()` and use Kurve to plan editable graphs. Python builds features in your runtime. The Modal examples send encoded features and historical labels through Kurve for hosted inference.

| Question | Notebook | Google Colab | Terminal script | Result |
| --- | --- | --- | --- | --- |
| Who will order in the next 30 days? | [Orders](demo.ipynb) | [Open in Colab](https://colab.research.google.com/github/kurveai/kurveclient/blob/main/examples/demo.ipynb) | [demo.py](demo.py) | Probabilities and validation AUC |
| How do Modal-hosted models compare with CatBoost? | [TabICL and KumoTabular](modal_tfm.ipynb) | [Open in Colab](https://colab.research.google.com/github/kurveai/kurveclient/blob/main/examples/modal_tfm.ipynb) | [modal_tfm.py](modal_tfm.py) | Holdout ROC AUC, log loss and order probabilities |
| How much will each customer spend? | [Revenue](revenue.ipynb) | [Open in Colab](https://colab.research.google.com/github/kurveai/kurveclient/blob/main/examples/revenue.ipynb) | [revenue.py](revenue.py) | A YAML sum target, prepared data and a baseline comparison |
| Which active sellers will go 30 days without an order? | [Olist seller churn](olist_seller_churn.ipynb) | [Open in Colab](https://colab.research.google.com/github/kurveai/kurveclient/blob/main/examples/olist_seller_churn.ipynb) | [olist_seller_churn.py](olist_seller_churn.py) | Churn probabilities and a recency baseline |
| How well does hosted TabICL predict Olist seller churn? | [Olist with TabICL](olist_seller_churn_tabicl.ipynb) | [Open in Colab](https://colab.research.google.com/github/kurveai/kurveclient/blob/main/examples/olist_seller_churn_tabicl.ipynb) | [olist_seller_churn_tabicl.py](olist_seller_churn_tabicl.py) | ROC AUC and average precision |
| Who will earn a badge? | [Stack badges](relbench_stack.ipynb) | [Open in Colab](https://colab.research.google.com/github/kurveai/kurveclient/blob/main/examples/relbench_stack.ipynb) | [relbench_stack.py](relbench_stack.py) | 90-day forecast and official user-badge test ROC AUC |
| Which learner ranks badge earners best? | [Compare three learners](relbench_stack_learners.ipynb) | [Open in Colab](https://colab.research.google.com/github/kurveai/kurveclient/blob/main/examples/relbench_stack_learners.ipynb) | [relbench_stack_learners.py](relbench_stack_learners.py) | Test ROC AUC, average precision, log loss and runtime |
| Who will contribute again? | [Stack engagement](relbench_stack_engagement.ipynb) | [Open in Colab](https://colab.research.google.com/github/kurveai/kurveclient/blob/main/examples/relbench_stack_engagement.ipynb) | [relbench_stack_engagement.py](relbench_stack_engagement.py) | user-engagement test ROC AUC |
| How many upvotes will a question receive? | [Stack upvotes](relbench_stack_votes.ipynb) | [Open in Colab](https://colab.research.google.com/github/kurveai/kurveclient/blob/main/examples/relbench_stack_votes.ipynb) | [relbench_stack_votes.py](relbench_stack_votes.py) | post-votes test MAE |
| Which users will visit or click multiple ads? | [Avito benchmark tasks](relbench_avito_tasks.ipynb) | [Open in Colab](https://colab.research.google.com/github/kurveai/kurveclient/blob/main/examples/relbench_avito_tasks.ipynb) | [relbench_avito_tasks.py](relbench_avito_tasks.py) | user-visits and user-clicks test ROC AUC |
| Who will return to Avito in three days? | [Avito returns](relbench_avito.ipynb) | [Open in Colab](https://colab.research.google.com/github/kurveai/kurveclient/blob/main/examples/relbench_avito.ipynb) | [relbench_avito.py](relbench_avito.py) | Custom forecast for prior visitors |

## Inspect the saved results

The local inference notebooks and the Olist TabICL notebook include saved results. Run the Modal orders example to see its results. `kurveclient.show_graph()` draws the joins used for the prediction and links to the original compute graph and schema. Run the notebook while signed in to generate links for your account. An example's saved graph may be private to the person who ran it.

## Terminal and Jupyter

From the repository root, use a fresh Python 3.12 environment. The examples extra adds RelBench, KaggleHub, CatBoost and Jupyter. Sign in with a browser on the same machine as Python when prompted.

```bash
python -m pip install -e ".[examples]"
python examples/demo.py
python examples/revenue.py
python examples/olist_seller_churn.py
python examples/relbench_stack.py
python examples/relbench_stack_engagement.py
python examples/relbench_stack_votes.py
python examples/relbench_avito_tasks.py
python examples/relbench_avito.py
```

For notebooks, run `python -m jupyterlab examples`, select a notebook and run all cells in order. With `kurveclient.predict()`, inspect `result.training`, `result.holdout`, `result.prod`, `result.model` and `result.predictions`. To keep the scores, use `result.predictions.to_parquet("predictions.parquet", index=False)`. The Avito benchmark notebook uses `prepare()` to share a feature graph across two tasks with labels from RelBench. Its predictions are in `task_predictions`.

## Use a Modal-hosted tabular foundation model

[Open the comparison in Colab](https://colab.research.google.com/github/kurveai/kurveclient/blob/main/examples/modal_tfm.ipynb) or run `python examples/modal_tfm.py` after installing the examples extra. A CPU runtime is enough. Sign in to demo.kurve.ai with a Kurve account that has hosted inference enabled. Kurve manages the Modal credentials.

The example generates 180 synthetic customers, runs CatBoost locally and reuses the saved graph for TabICL and KumoTabular. Each hosted model incurs two inference requests, one for holdout and one for production. Running both uses four billable requests. You can remove a model from `models` before running the comparison. If hosted access is disabled, the notebook shows the local baseline and explains the missing access.

## Compare CatBoost, TabPFN and TabICL

[Stack badge comparison](relbench_stack_learners.ipynb) calls `kurveclient.prepare()` once. All three learners use the same features, labeled snapshots and test users. The second code cell installs the comparison packages. For a terminal run or a preconfigured kernel, install both extras first.

```bash
python -m pip install -e ".[examples,learners]"
python examples/relbench_stack_learners.py
```

The first run downloads local model weights. [TabPFN-3](https://huggingface.co/Prior-Labs/tabpfn_3) may require separate sign-in and acceptance of its terms. [TabICL](https://huggingface.co/jingang/TabICL) downloads from Hugging Face. Cache both models before enabling `HF_HUB_OFFLINE`.

The default evaluates every test user. For local memory limits, each learner fits separately on the same fixed groups of up to 1,200 users. Grouping reduces the training history each fit can learn from. For a quick single-fit comparison, set `sample_size = 1_200`. With enough GPU memory, set `users_per_fit = None` for one fit on the entire selected history. The `results` table summarizes each learner and `predictions` holds the three probabilities per user.

## Google Colab

1. Choose **Open in Colab** above, start a fresh hosted runtime and select **Runtime → Run all**. The first code cell runs `!pip install kurveclient`. Examples that need extra packages install them in the next cell.
2. Open the sign-in link shown in the output and sign in to Kurve. Enter the code from your own notebook within ten minutes and select **Connect Python**.
3. Return to Colab. The waiting cell continues automatically. The session lasts up to eight hours in the current kernel. Sign in again after replacing the runtime.

Colab runs on Google's infrastructure. The two Modal examples also send encoded features and historical labels through Kurve to Modal. To keep files and feature rows on your computer, use a local inference example in Jupyter on your machine. Start with Orders or Revenue on a standard CPU runtime. Full RelBench runs may require more RAM, and the three-learner comparison benefits from a GPU.

## Where the data comes from

Orders and revenue use reproducible synthetic data. Stack and Avito use [RelBench](https://pypi.org/project/relbench/) 3.x. `relbench.load_dataset()` in RelBench 3.1 downloads and caches the public dataset on first use, which can take several minutes. Allow a few GB of free disk space. After both datasets are cached, you can set `HF_HUB_OFFLINE=1` to reuse the cache without network checks.

The Stack badge and engagement examples pass all seven original tables and their columns to Kurve's client, using RelBench's database through the scoring date. Engagement adds an activity table for the combined target while keeping posts, comments and votes separate for features. The notebooks print the selected join paths. Allow several GB of free RAM and temporary disk space for the post and edit text.

## Olist seller churn

The [Olist notebook](olist_seller_churn.ipynb) reads all nine CSVs from [Olist on Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce). Set `OLIST_DATA_DIR` to an extracted CSV directory or let the example check `data/olist` and `/usr/local/lake/olist`. If neither contains those files, KaggleHub downloads the dataset. You can also download the ZIP from Kaggle and point the example at the extracted directory.

```bash
OLIST_DATA_DIR=/usr/local/lake/olist python examples/olist_seller_churn.py
```

The graph links sellers to locations, purchases, item lines, new customers, new products, new categories, payments, reviews and low ratings. The notebook shows the row and feature counts for each table. Shared orders count once per seller. Only single-seller orders contribute payments at approval time and reviews at answer time.

Following the [RelArena task](https://github.com/PriorLabs/relarena/blob/main/examples/olist_seller_churn.yaml), a seller must have an order in the preceding 30 days to qualify. A seller with no order in the next 30 days counts as churned. The example reuses one saved graph with `prepare()` to select active sellers at each cutoff. It validates on May 15, 2018 and tests on June 15, 2018. Olist has no score in the RelBench paper. Compare the model with the time since the last order.

### Olist with TabICL on Modal

[Open the TabICL notebook in Colab](https://colab.research.google.com/github/kurveai/kurveclient/blob/main/examples/olist_seller_churn_tabicl.ipynb) or run `python examples/olist_seller_churn_tabicl.py`. It uses the same nine CSVs, active sellers and forecast dates as the CatBoost example. It requires hosted inference access on demo.kurve.ai. The client forwards numeric features and historical labels through Kurve to Modal. Seller IDs stay in Python.

The notebook groups all snapshots for each seller in one batch per split. Each seller gets a prediction based on the labeled history in that batch. The standard data uses 15 validation batches and 16 test batches. Each batch is a billable TabICL request. Inspect `predictions` for June 15 probabilities and `test_metrics` for ROC AUC and average precision against the observed orders.

The June 15, 2018 test set included 1,088 active sellers. Of those, 312 received no orders in the next 30 days. The saved runs scored the same sellers.

| Method | ROC AUC | Average precision |
| --- | ---: | ---: |
| TabICL on Modal | 0.7786 | 0.5530 |
| [Local CatBoost](olist_seller_churn.ipynb) | 0.7831 | 0.5565 |
| Time since last order | 0.6614 | 0.4180 |

## Reading the RelBench results

Each RelBench notebook cites [Robinson et al., RelBench](https://arxiv.org/abs/2407.20060). [Tables 6 and 7](https://arxiv.org/pdf/2407.20060#page=17) give five-run averages for LightGBM and relational deep learning. The single-learner notebooks show a seeded CatBoost run. Higher ROC AUC and lower mean absolute error (MAE) are better. Compare the paper with the corresponding test score only.

- The Stack examples use 3,650 days of history and three training cutoffs. Their training schedules differ from the paper. After fitting, they align predictions to every official test row by ID and date. The badge notebook separately evaluates its custom 90-day horizon and the 91-day RelBench labels. The upvote notebook reports raw MAE in votes per question.
- The Avito benchmark uses the packaged training, validation and test rows for both four-day tasks. Visits require at least two distinct ads. Clicks require at least two click records. The three-day return walkthrough asks a different question about previous visitors. Its ROC AUC is a custom metric.

## Choosing a run size and estimator

The default runs use all eligible entities. For quick trials in the `predict()` examples, set `sample_size = 10_000`. The client still reads and validates the full input, then keeps the selected entities and their histories. Use `sample_size = None` to evaluate the complete test set. Set `estimator = None` to try the SDK's default random forest. The Avito benchmark uses every official query and fits CatBoost directly.

## Editable graphs and local development

Every example sets `KURVE_API_ENDPOINT` to `https://demo.kurve.ai` before login, even if your shell or notebook kernel previously used a local server. Kurve receives schema metadata, the target structure and aggregate relationship checks. The SDK keeps raw rows in Python and prints an editable graph URL. Rerunning the same target and schema fetches the saved operations.

To run an example against another deployment, edit the `KURVE_API_ENDPOINT` assignment in that notebook or script.

## Updating an example

Edit the `.py` source using `# %%` and `# %% [markdown]` cells. Regenerate the notebooks from the repository root. The builder keeps outputs for unchanged code cells. It clears results starting at the first changed code cell. Rerun that notebook before committing, and review the outputs for local paths and private information.

```bash
python scripts/build_notebooks.py
python scripts/build_notebooks.py --check
python -m unittest discover -s tests -p test_examples.py
KURVE_TEST_RELBENCH=1 python -m unittest discover -s tests -p test_examples.py
```

The last command requires both extras and a Kurve login. It runs the local inference scripts and opens each corresponding notebook in a fresh kernel. It skips both Modal examples to avoid GPU charges. It may download the two RelBench datasets and Olist.
