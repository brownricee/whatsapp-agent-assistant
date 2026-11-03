# Purge past-term course data instead of archiving it

Once a Course's term has ended (plus a 14-day grace period), all of its data is deleted: Syllabi, raw text, chunks, embeddings, Deadlines, Grading Components and Grades. There is no archived state. We chose this over archiving because stale material in retrieval can cause wrong answers, storage stays small, and no query needs an "is archived" filter that could be forgotten. The cost is that old grades and syllabi are unrecoverable; the user is warned before the purge and can extend a Course with "keep".
