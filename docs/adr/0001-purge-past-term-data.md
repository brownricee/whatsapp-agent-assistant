# Purge past-term course data instead of archiving it

Once a Course's term has ended (plus a 14-day grace period), all of its data is deleted: Syllabi, raw text, chunks, embeddings, Deadlines, Grading Components and Grades. There is no archived state. We chose this over archiving because stale material in retrieval can cause wrong answers, storage stays small, and no query needs an "is archived" filter that could be forgotten. The cost is that old grades and syllabi are unrecoverable; the user is warned in their next reply before the purge (the bot never messages first) and can extend a Course with "keep".

The warning is best effort. The purge runs on its date whether or not the user has messaged since the term ended. Waiting until a warning has been seen was rejected: without proactive messages it can't be guaranteed, and a user who goes quiet would keep stale material in retrieval indefinitely, which is the thing this decision exists to prevent.
