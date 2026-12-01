# Data Science Labs: From Messy Data to a Churn Model

Two hands-on, self-paced labs that take a learner from a messy real-world export to a working, evaluated machine learning model. Both labs use one telecom customer churn scenario, so the second builds directly on the first.

| Lab | Topic | Time | Skills |
|---|---|---|---|
| [Lab 1](labs/01_data_wrangling_eda.ipynb) | Cleaning and exploring messy customer data | 60 to 75 min | Data wrangling, data types, missing values, outliers, EDA, visualization |
| [Lab 2](labs/02_churn_prediction_sklearn.ipynb) | Predicting churn with scikit-learn | 75 to 90 min | Train/test splits, baselines, pipelines, precision and recall, thresholds |

**Audience:** working professionals moving into data science who know basic Python and have seen pandas before.

## Design approach

The labs are built on a few principles from adult learning research:

- **Worked example, then practice.** Each technique is shown once in full, then the learner applies it to a different column. This keeps cognitive load manageable for beginners.
- **Scaffolding that fades.** Early exercises give tips and patterns to copy; later ones give only the goal.
- **Pause and predict prompts.** Learners guess an outcome before running code, which makes surprises (like 87% accuracy that catches zero churners) memorable.
- **Immediate, hint-based feedback.** Check cells confirm a correct answer or give a hint without revealing the solution. See [`checks.py`](checks.py).
- **Retrieval practice.** Each lab ends with recall questions whose answers stay hidden until the learner has tried.
- **Business framing.** Every technical choice is tied to a decision someone would make, such as which threshold suits the retention team's budget.

## Repository layout

```
data/
  generate_data.py              # Seeded generator for the synthetic dataset
  telecom_customers_raw.csv     # Messy input for Lab 1
  telecom_customers_clean.csv   # Clean output of Lab 1, input for Lab 2
labs/                           # Learner versions with exercises
solutions/                      # Fully worked versions, executed with outputs
checks.py                       # Self-check functions used by the exercises
```

## Reproducibility

- The dataset is **fully synthetic** (no real customer data) and generated with a fixed random seed. Run `python data/generate_data.py` to recreate it exactly.
- All splits and models use `random_state=42`, so results match the solution notebooks.
- Solution notebooks are executed end to end before each release to confirm every check passes.

## Run the labs

**Option 1: local Python**
```bash
pip install -r requirements.txt
jupyter lab
```
Open `labs/01_data_wrangling_eda.ipynb` and work through it in order.

**Option 2: Docker**
```bash
docker build -t ds-labs .
docker run -p 8888:8888 ds-labs
```
Then open the link printed in the terminal.

**Option 3: Google Colab**
Open a new Colab notebook and run:
```python
!git clone https://github.com/<your-username>/data-science-labs.git
%cd data-science-labs/labs
```
Then open the lab notebooks from the Colab file browser.

## Assessment

Each lab includes automatically checked exercises plus open reflection prompts. For a graded version, a reviewer can use this rubric for the Lab 2 reflection ("Which model would you hand to the retention team?"):

| Level | Description |
|---|---|
| Strong | Picks a model using recall and precision, not accuracy; names a limitation; links the threshold to the cost of errors |
| Developing | Uses the right metrics but does not connect them to the business decision |
| Beginning | Relies on accuracy or picks the most complex model without justification |
