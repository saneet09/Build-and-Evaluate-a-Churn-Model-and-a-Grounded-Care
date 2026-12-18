# Build-and-Evaluate-a-Churn-Model-and-a-Grounded-Care
Build and Evaluate — deliver a working solution with measurable outcomes and documented trade-offs. Today every number the team quotes was typed in by hand, nobody can say how a figure was produced, and nobody has written down what each design choice cost.




Part A \
How to run Part A? \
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
How to run Part B ?** \
-python build_db.py <br>
-python run_queries.py \
-cp outputs/sql_q09_features.csv outputs/subscriber_features.csv (or Copy-Item on Windows) \
-python part_b_reconcile.py <br>

B-1 <br>
Q07 and Q08 on 100 million rows the engine i will pick is DuckDB is typically preferred for analytical window queries and large columnar/in-memory scans or SQLite if kept strictly on-disk/single-file—explain.

B-2 <br>
Use UNION ALL when counting total category-ticket occurrences or preserving duplicates, and UNION when counting distinct entities.

**Part C ** <br>
**How to run Part C ?**  <br>
-python part_c_stats.py <br>
-pytest -q tests/test_charts.py | tee outputs/pytest_charts.txt <br>


**C-1** <br>
**T1** H0 states the mean resolution time for closed tickets is 24 hours, and H1 states it is not 24 hours. A one-sample t-test is used because we are comparing one sample mean against a fixed target value rather than two groups or counts <br>
**T2** H0 states weekday and weekend closed tickets have the same mean resolution time, and H1 states their means differ. A two-sample comparison is used because we are comparing two independent ticket groups on a continuous metric. <br>
**T3** H0 states the mean difference (hours_before - hours_after) across the 30 agents is 0, and H1 states the mean difference is not 0. A paired t-test is used because the before and after measurements come from the same 30 agents rather than independent groups. <br>
**T4** H0 states mean resolution time is equal across Bengaluru, Delhi, Hyderabad, and Mumbai, and H1 states at least one city differs. One-way ANOVA is used rather than a two-group test because there are four independent city groups compared on a continuous mean. <br>
**T5** H0 states support channel mix is independent of the four metro cities, and H1 states channel mix depends on city. A chi-square test of independence is used because both city and channel are categorical counts in a contingency table rather than continuous means.

**C-2**
In the error-rate simulation, the measured Type I error rate when the true mean is 24 stays close to the nominal 0.05 level at both sample size 40 (around 0.0685) and sample size 160 (around 0.0555). At a true mean of 28 hours, statistical power rises from about 0.26 with 40 tickets to about 0.8915 with 160 tickets. Moving from 40 to 160 tickets per study costs 120 extra tickets per study, or 240 extra tickets when comparing the two scenarios at a true mean of 28 hours.

**C-3**
Aimed at regional care leads, the city bar chart shows that average resolution time across the four metro cities sits around 26 hours—highest in Hyderabad at roughly 30.1 hours and lowest in Bengaluru at roughly 23.5 hours—and a bar chart anchored at zero suits comparing discrete city averages directly. Aimed at care operations analysts, the resolution histogram shows that across 3,492 closed tickets (median 21.9 hours, mean 26.07 hours, positive skew around 2.06), most tickets resolve relatively quickly while a long right tail stretches much higher, and a histogram suits showing the shape and spread of a continuous distribution.

**C-4**
For sending slow tickets to manual review, the 1.5 times interquartile range rule flags about 160 tickets. A stricter 3.0 times interquartile range rule flags only about 34 tickets, saving review effort but missing around 126 moderately slow tickets that could still point to stalled cases. Conversely, a looser 1.0 times interquartile range rule flags about 254 tickets, catching more slow cases at the cost of reviewing roughly 94 extra tickets.


**Part D**<br>
**How to run Part D? **  <br>
python part_d_model.py <br>
**D-1**<br>
Cancellation reason (single-feature ROC-AUC around 1.000) and retention offer declined (around 0.923) are leaks because they get recorded during or after the cancellation flow, once churn is already happening or decided rather than beforehand. Adding them pushes test ROC-AUC from roughly 0.860 to 1.000. In production, a simple event-timestamp check against the prediction cutoff—plus flagging post-cancellation workflow fields—would catch them early.<br>
**D-2**<br>
I would ship logistic regression because it leads on cross-validated ROC-AUC (around 0.878, F1 around 0.545) with almost no gap between training accuracy (around 0.902) and cross-validated accuracy. I would drop the unpruned decision tree on entropy (CV ROC-AUC around 0.671, training accuracy 1.000) and the 100-tree random forest (CV ROC-AUC around 0.851, training accuracy 1.000) since both overfit heavily and score lower on CV ranking. Logistic regression gives up non-linear feature interactions, though it is fast and easy to explain.<br>
**D-3**<br>
For a retention call list, I would use balanced class weights because recall jumps to roughly 0.758 compared to about 0.348 with no adjustment, letting agents reach many more real churners. The catch is lower precision (around 0.373 vs. 0.657) and lower test accuracy (around 0.791 vs. 0.885), meaning more calls go to subscribers who would not have churned.<br>
**D-4**<br>
Picking the F1-optimal threshold (0.25, around 26,700 Rupees net value) instead of the net-value threshold (0.30, around 27,160 Rupees net value) costs roughly 460 Rupees across the 478 test subscribers. If outreach cost doubles from 500 Rupees to 1,000 Rupees per call, calling becomes much harder to justify and the best threshold on the tested grid moves up to 0.70 (around 8,880 Rupees net value), or higher beyond 0.70.<br>
**D-5**<br>
Monthly usage change carries a negative weight (around -0.94) and monthly charges carry a positive weight (around 0.90), so the team can send proactive check-ins when a customer's data usage drops sharply and review high-bill accounts for better plan fit or billing clarity. Neither coefficient proves cause and effect, since the weights only capture associations in past data rather than controlled retention tests.<br>


**Part E**<br>
**How to run Part E? **  <br>
python part_e_extract.py <br>
python rag.py <br>
python guards.py <br>
pytest -q tests/test_app.py | tee outputs/pytest_app.txt <br>
python part_e_queue.py <br>




