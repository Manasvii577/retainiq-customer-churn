SELECT
    customerID,
    Contract,
    tenure,
    MonthlyCharges,
    Health_Score,
    Retention_Action
FROM customers
WHERE Churn = 'No' AND Risk_Segment = 'High Risk'
ORDER BY MonthlyCharges DESC
LIMIT 10;