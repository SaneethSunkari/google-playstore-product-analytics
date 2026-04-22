WITH type_averages AS (
  SELECT
    category,
    type,
    ROUND(AVG(rating), 2) AS avg_rating
  FROM apps
  GROUP BY category, type
)
SELECT
  category,
  type,
  avg_rating,
  ROUND(AVG(avg_rating) OVER (PARTITION BY category), 2) AS category_avg,
  ROUND(avg_rating - AVG(avg_rating) OVER (PARTITION BY category), 2) AS delta_from_avg
FROM type_averages
ORDER BY category, type;

