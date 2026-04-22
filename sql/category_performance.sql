SELECT
  category,
  COUNT(*) AS total_apps,
  ROUND(AVG(rating), 2) AS avg_rating,
  ROUND(AVG(reviews), 0) AS avg_reviews,
  SUM(CASE WHEN type = 'Free' THEN 1 ELSE 0 END) AS free_apps,
  SUM(CASE WHEN type = 'Paid' THEN 1 ELSE 0 END) AS paid_apps
FROM apps
GROUP BY category
ORDER BY avg_rating DESC;

