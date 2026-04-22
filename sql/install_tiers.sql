SELECT
  CASE
    WHEN installs >= 10000000 THEN 'Tier 1: 10M+'
    WHEN installs >= 1000000 THEN 'Tier 2: 1M-10M'
    WHEN installs >= 100000 THEN 'Tier 3: 100K-1M'
    ELSE 'Tier 4: <100K'
  END AS install_tier,
  COUNT(*) AS app_count,
  ROUND(AVG(rating), 2) AS avg_rating,
  ROUND(AVG(reviews), 0) AS avg_reviews
FROM apps
GROUP BY install_tier
ORDER BY app_count DESC;

