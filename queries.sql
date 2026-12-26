-- name: q01_filter
SELECT s.subscriber_id, s.name, s.city, s.monthly_charges_inr
FROM subscribers AS s
WHERE s.city IN ('Delhi', 'Pune')
  AND s.monthly_charges_inr BETWEEN 600 AND 900
  AND s.name LIKE 'A%'
ORDER BY s.monthly_charges_inr DESC, s.subscriber_id
LIMIT 10 OFFSET 5;

-- name: q02_plan_summary
SELECT s.plan_id,
       COUNT(*) AS subscribers,
       ROUND(AVG(s.monthly_charges_inr), 2) AS avg_charges_inr,
       ROUND(100.0 * SUM(s.churned) / COUNT(*), 2) AS churn_rate_pct
FROM subscribers AS s
INNER JOIN plans AS p ON p.plan_id = s.plan_id
GROUP BY s.plan_id
ORDER BY s.plan_id;

-- name: q03_plan_leftjoin
SELECT p.plan_id, p.plan_name, COUNT(s.subscriber_id) AS subscribers
FROM plans AS p
LEFT JOIN subscribers AS s ON s.plan_id = p.plan_id
GROUP BY p.plan_id, p.plan_name
ORDER BY p.plan_id;

-- name: q04_idle_agents
SELECT a.agent_id, a.agent_name
FROM agents AS a
LEFT JOIN tickets AS t ON t.agent_id = a.agent_id
WHERE t.agent_id IS NULL
ORDER BY a.agent_id;

-- name: q05_set_operations
WITH billing_all AS (
    SELECT subscriber_id FROM tickets WHERE category = 'billing'
),
router_all AS (
    SELECT subscriber_id FROM tickets WHERE category = 'router'
),
billing AS (
    SELECT DISTINCT subscriber_id FROM billing_all
),
router AS (
    SELECT DISTINCT subscriber_id FROM router_all
)
SELECT
    (SELECT COUNT(*) FROM (SELECT subscriber_id FROM billing UNION ALL SELECT subscriber_id FROM router)) AS n_union_all,
    (SELECT COUNT(*) FROM (SELECT subscriber_id FROM billing UNION SELECT subscriber_id FROM router)) AS n_union,
    (SELECT COUNT(*) FROM (SELECT subscriber_id FROM billing INTERSECT SELECT subscriber_id FROM router)) AS n_intersect,
    (SELECT COUNT(*) FROM (SELECT subscriber_id FROM billing EXCEPT SELECT subscriber_id FROM router)) AS n_billing_only;

-- name: q06_slow_billing_subscribers
WITH closed_billing AS (
    SELECT subscriber_id, resolution_hours
    FROM tickets
    WHERE category = 'billing' AND resolution_hours IS NOT NULL
),
per_subscriber AS (
    SELECT subscriber_id,
           COUNT(*) AS n_tickets,
           AVG(resolution_hours) AS avg_hours
    FROM closed_billing
    GROUP BY subscriber_id
)
SELECT subscriber_id,
       n_tickets,
       ROUND(avg_hours, 2) AS avg_hours
FROM per_subscriber
WHERE avg_hours > (SELECT AVG(resolution_hours) FROM closed_billing)
ORDER BY avg_hours DESC, subscriber_id
LIMIT 5;

-- name: q07_top_per_city
WITH ranked AS (
    SELECT city, subscriber_id, monthly_charges_inr,
           ROW_NUMBER() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id) AS row_num,
           RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS rnk,
           DENSE_RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS dense_rnk,
           ROUND(AVG(monthly_charges_inr) OVER (PARTITION BY city), 2) AS city_avg_charges_inr
    FROM subscribers
)
SELECT city, subscriber_id, monthly_charges_inr, row_num, rnk, dense_rnk, city_avg_charges_inr
FROM ranked
WHERE row_num <= 3
ORDER BY city, row_num;

-- name: q08_usage_trend
WITH usage_windows AS (
    SELECT subscriber_id, month, data_gb,
           LAG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month) AS usage_sep_gb,
           AVG(data_gb) OVER (
               PARTITION BY subscriber_id ORDER BY month
               ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
           ) AS usage_3m_avg_gb
    FROM monthly_usage
)
SELECT subscriber_id,
       data_gb AS usage_oct_gb,
       usage_sep_gb,
       ROUND((data_gb - usage_sep_gb) * 100.0 / usage_sep_gb, 2) AS usage_change_pct,
       ROUND(usage_3m_avg_gb, 2) AS usage_3m_avg_gb
FROM usage_windows
WHERE month = '2026-10'
ORDER BY subscriber_id;

-- name: q09_features
WITH ticket_stats AS (
    SELECT subscriber_id,
           COUNT(*) AS tickets_90d,
           ROUND(AVG(resolution_hours), 2) AS avg_resolution_hours
    FROM tickets
    GROUP BY subscriber_id
),
high_tickets AS (
    SELECT subscriber_id, COUNT(*) AS high_priority_tickets
    FROM tickets
    WHERE priority = 'High'
    GROUP BY subscriber_id
),
usage_trend AS (
    SELECT subscriber_id,
           ROUND((data_gb - usage_sep_gb) * 100.0 / usage_sep_gb, 2) AS usage_change_pct,
           ROUND(usage_3m_avg_gb, 2) AS usage_3m_avg_gb
    FROM (
        SELECT subscriber_id, month, data_gb,
               LAG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month) AS usage_sep_gb,
               AVG(data_gb) OVER (
                   PARTITION BY subscriber_id ORDER BY month
                   ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
               ) AS usage_3m_avg_gb
        FROM monthly_usage
    )
    WHERE month = '2026-10'
)
SELECT s.subscriber_id,
       p.line,
       s.contract,
       s.tenure_months,
       s.monthly_charges_inr,
       s.support_calls_30d,
       s.autopay,
       ts.tickets_90d,
       ts.avg_resolution_hours,
       ht.high_priority_tickets,
       ut.usage_change_pct,
       ut.usage_3m_avg_gb,
       s.cancellation_reason,
       s.retention_offer_declined,
       s.churned
FROM subscribers AS s
INNER JOIN plans AS p ON p.plan_id = s.plan_id
LEFT JOIN ticket_stats AS ts ON ts.subscriber_id = s.subscriber_id
LEFT JOIN high_tickets AS ht ON ht.subscriber_id = s.subscriber_id
LEFT JOIN usage_trend AS ut ON ut.subscriber_id = s.subscriber_id
ORDER BY s.subscriber_id;
