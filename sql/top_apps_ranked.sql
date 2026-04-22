WITH ranked AS (
  SELECT
    app,
    category,
    reviews,
    rating,
    RANK() OVER (PARTITION BY category ORDER BY reviews DESC) AS rank_in_category
  FROM apps
)
SELECT
  app,
  category,
  reviews,
  rating,
  rank_in_category
FROM ranked
WHERE rank_in_category <= 3
ORDER BY category, rank_in_category;

