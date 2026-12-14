# Build-and-Evaluate-a-Churn-Model-and-a-Grounded-Care
Build and Evaluate — deliver a working solution with measurable outcomes and documented trade-offs. Today every number the team quotes was typed in by hand, nobody can say how a figure was produced, and nobody has written down what each design choice cost.




Part A \
How to run Part A \
-python generate_data.py \
-python part_a_ingest.py \
-python schema_check.py \
-python part_a_clean.py \
A-1 \
Left unaddressed, 60 rows with missing monthly charges and 8 rows with non-positive monthly charges in the audit report would distort billing-driven churn signals because monthly charges drive churn propensity and interact with contract terms. Similarly, 6 rows with out-of-range tenure and 90 rows with missing tenure would corrupt tenure-based retention patterns if left uncorrected. Finally, 20 duplicate keys after exact duplicates and 30 exact duplicate rows would over-weight certain subscribers or bring in stale billing figures if not deduplicated before modeling.
\
A-2 \
We chose the median charge within each plan, which achieved a mean absolute error of about 50.25 Rupees per subscriber in the imputation experiment. Using the overall mean (about 194.38 Rupees) or overall median (about 187.15 Rupees) would have cost roughly 144.13 Rupees or 136.90 Rupees more in average error per imputed subscriber because plan prices span a wide range from 299 Rupees up to 1,199 Rupees before add-on charges
\
**Part B \
How to run Part B** \
-python build_db.py <br>
-python run_queries.py \
-cp outputs/sql_q09_features.csv outputs/subscriber_features.csv (or Copy-Item on Windows) \
-python part_b_reconcile.py <br>

B-1 <br>
Q07 and Q08 on 100 million rows the engine i will pick is DuckDB is typically preferred for analytical window queries and large columnar/in-memory scans or SQLite if kept strictly on-disk/single-file—explain.

B-2 <br>
Use UNION ALL when counting total category-ticket occurrences or preserving duplicates, and UNION when counting distinct entities.

**Part C ** <br>
**How to run Part C**  <br>

-python part_c_stats.py <br>
-pytest -q tests/test_charts.py | tee outputs/pytest_charts.txt <br>



