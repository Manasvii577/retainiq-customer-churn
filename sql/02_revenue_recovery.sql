SELECT
    Risk_Segment,
    Retention_Action,
    COUNT(*) AS active_customers,
    ROUND(SUM(MonthlyCharges), 2) AS active_mrr,
    ROUND(AVG(ML_Churn_Prob), 4) AS avg_ml_churn_prob,
    ROUND(SUM(
        CASE
            WHEN Risk_Segment = 'High Risk' THEN MonthlyCharges * 0.25
            WHEN Risk_Segment = 'Medium Risk' THEN MonthlyCharges * 0.10
            ELSE 0
        END
    ), 2) AS simulated_recovered_mrr
FROM customers
WHERE Churn = 'No'
GROUP BY Risk_Segment, Retention_Action
ORDER BY simulated_recovered_mrr DESC;