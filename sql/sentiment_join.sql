SELECT
  a.app,
  a.rating,
  a.category,
  COUNT(r.translated_review) AS review_count,
  ROUND(AVG(r.sentiment_polarity), 3) AS avg_sentiment,
  ROUND(AVG(r.sentiment_subjectivity), 3) AS avg_subjectivity
FROM apps a
JOIN reviews r ON a.app = r.app
GROUP BY a.app, a.rating, a.category
HAVING COUNT(r.translated_review) >= 10
ORDER BY avg_sentiment DESC;
