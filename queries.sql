-- name: q01_filter
SELECT
    subscriber_id,
    name,
    city,
    monthly_charges_inr
FROM subscribers
WHERE city IN ('Delhi', 'Pune')
  AND monthly_charges_inr BETWEEN 600 AND 900
  AND name LIKE 'A%'
ORDER BY monthly_charges_inr DESC, subscriber_id ASC
LIMIT 10 OFFSET 5;

-- name: q02_plan_summary
SELECT
    p.plan_id,
    COUNT(s.subscriber_id) AS subscribers,
    AVG(s.monthly_charges_inr) AS avg_charges_inr,
    100.0 * SUM(s.churned) / COUNT(s.subscriber_id) AS churn_rate_pct
FROM plans p
INNER JOIN subscribers s
    ON p.plan_id = s.plan_id
GROUP BY p.plan_id
ORDER BY p.plan_id ASC;

-- name: q03_plan_leftjoin
SELECT
    p.plan_id,
    p.plan_name,
    COUNT(s.subscriber_id) AS subscribers
FROM plans p
LEFT JOIN subscribers s
    ON p.plan_id = s.plan_id
GROUP BY p.plan_id, p.plan_name
ORDER BY p.plan_id ASC;

-- name: q04_idle_agents
SELECT
    a.agent_id,
    a.agent_name
FROM agents a
LEFT JOIN tickets t
    ON a.agent_id = t.agent_id
WHERE t.ticket_id IS NULL
ORDER BY a.agent_id ASC;

-- name: q05_set_operations
WITH billing_subs AS (
    SELECT DISTINCT subscriber_id
    FROM tickets
    WHERE category = 'billing'
),
router_subs AS (
    SELECT DISTINCT subscriber_id
    FROM tickets
    WHERE category = 'router'
),
union_all_rows AS (
    SELECT subscriber_id FROM billing_subs
    UNION ALL
    SELECT subscriber_id FROM router_subs
),
union_rows AS (
    SELECT subscriber_id FROM billing_subs
    UNION
    SELECT subscriber_id FROM router_subs
),
intersect_rows AS (
    SELECT subscriber_id FROM billing_subs
    INTERSECT
    SELECT subscriber_id FROM router_subs
),
billing_only_rows AS (
    SELECT subscriber_id FROM billing_subs
    EXCEPT
    SELECT subscriber_id FROM router_subs
)
SELECT
    (SELECT COUNT(*) FROM union_all_rows) AS n_union_all,
    (SELECT COUNT(*) FROM union_rows) AS n_union,
    (SELECT COUNT(*) FROM intersect_rows) AS n_intersect,
    (SELECT COUNT(*) FROM billing_only_rows) AS n_billing_only;

-- name: q06_slow_billing_subscribers
WITH sub_billing AS (
    SELECT
        subscriber_id,
        COUNT(*) AS n_tickets,
        AVG(resolution_hours) AS avg_hours
    FROM tickets
    WHERE category = 'billing'
      AND resolution_hours IS NOT NULL
    GROUP BY subscriber_id
),
filtered_billing AS (
    SELECT
        subscriber_id,
        n_tickets,
        avg_hours
    FROM sub_billing
    WHERE avg_hours > (
        SELECT AVG(resolution_hours)
        FROM tickets
        WHERE category = 'billing'
          AND resolution_hours IS NOT NULL
    )
)
SELECT
    subscriber_id,
    n_tickets,
    avg_hours
FROM filtered_billing
ORDER BY avg_hours DESC, subscriber_id ASC
LIMIT 5;

-- name: q07_top_per_city
WITH ranked AS (
    SELECT
        city,
        subscriber_id,
        monthly_charges_inr,
        ROW_NUMBER() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC, subscriber_id ASC
        ) AS row_num,
        RANK() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC
        ) AS rnk,
        DENSE_RANK() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC
        ) AS dense_rnk,
        AVG(monthly_charges_inr) OVER (
            PARTITION BY city
        ) AS city_avg_charges_inr
    FROM subscribers
)
SELECT
    city,
    subscriber_id,
    monthly_charges_inr,
    row_num,
    rnk,
    dense_rnk,
    city_avg_charges_inr
FROM ranked
WHERE row_num <= 3
ORDER BY city ASC, row_num ASC, subscriber_id ASC;

-- name: q08_usage_trend
WITH monthly_series AS (
    SELECT
        s.subscriber_id,
        u.month,
        u.data_gb,
        LAG(u.data_gb, 1) OVER (
            PARTITION BY s.subscriber_id
            ORDER BY u.month ASC
        ) AS prev_month_gb,
        AVG(u.data_gb) OVER (
            PARTITION BY s.subscriber_id
            ORDER BY u.month ASC
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS rolling_3m_avg
    FROM subscribers s
    INNER JOIN monthly_usage u
        ON s.subscriber_id = u.subscriber_id
),
oct_rows AS (
    SELECT
        subscriber_id,
        data_gb AS usage_oct_gb,
        prev_month_gb AS usage_sep_gb,
        CASE
            WHEN prev_month_gb IS NULL OR prev_month_gb = 0 THEN NULL
            ELSE ROUND(((data_gb - prev_month_gb) * 100.0) / prev_month_gb, 2)
        END AS usage_change_pct,
        ROUND(rolling_3m_avg, 2) AS usage_3m_avg_gb
    FROM monthly_series
    WHERE month = '2026-10'
)
SELECT
    subscriber_id,
    usage_oct_gb,
    usage_sep_gb,
    usage_change_pct,
    usage_3m_avg_gb
FROM oct_rows
ORDER BY subscriber_id ASC;

-- name: q09_features
WITH all_tickets AS (
    SELECT
        subscriber_id,
        COUNT(*) AS tickets_90d,
        AVG(CASE WHEN resolution_hours IS NOT NULL THEN resolution_hours END) AS avg_resolution_hours
    FROM tickets
    GROUP BY subscriber_id
),
high_prio AS (
    SELECT
        subscriber_id,
        COUNT(*) AS high_priority_tickets
    FROM tickets
    WHERE priority = 'High'
    GROUP BY subscriber_id
),
oct_usage AS (
    WITH ordered_usage AS (
        SELECT
            subscriber_id,
            month,
            data_gb,
            LAG(data_gb, 1) OVER (
                PARTITION BY subscriber_id
                ORDER BY month ASC
            ) AS sep_gb,
            AVG(data_gb) OVER (
                PARTITION BY subscriber_id
                ORDER BY month ASC
                ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
            ) AS avg_3m
        FROM monthly_usage
    )
    SELECT
        subscriber_id,
        CASE
            WHEN sep_gb IS NULL OR sep_gb = 0 THEN NULL
            ELSE ROUND(((data_gb - sep_gb) * 100.0) / sep_gb, 2)
        END AS usage_change_pct,
        ROUND(avg_3m, 2) AS usage_3m_avg_gb
    FROM ordered_usage
    WHERE month = '2026-10'
)
SELECT
    s.subscriber_id,
    p.line,
    s.contract,
    s.tenure_months,
    s.monthly_charges_inr,
    s.support_calls_30d,
    s.autopay,
    t.tickets_90d,
    ROUND(t.avg_resolution_hours, 2) AS avg_resolution_hours,
    h.high_priority_tickets,
    u.usage_change_pct,
    u.usage_3m_avg_gb,
    s.cancellation_reason,
    s.retention_offer_declined,
    s.churned
FROM subscribers s
INNER JOIN plans p
    ON s.plan_id = p.plan_id
LEFT JOIN all_tickets t
    ON s.subscriber_id = t.subscriber_id
LEFT JOIN high_prio h
    ON s.subscriber_id = h.subscriber_id
LEFT JOIN oct_usage u
    ON s.subscriber_id = u.subscriber_id
ORDER BY s.subscriber_id ASC;