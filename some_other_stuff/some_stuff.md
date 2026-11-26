**The idea:** a zoo wants a "Smart Zoo Visit Assistant" app with two machine-learning features.

**Part A: predict how much a visit will cost (regression)**
- **Input:** details about a visit, such as party size, number of children, distance from the zoo, season, weather and membership.
- **Output:** a number, the expected spending in pounds.
- **What you did:**
  1. Explored and cleaned the data (removed duplicates, filled missing values).
  2. Trained five models and compared them.
  3. Picked the best one, Lasso, which is typically about £23 off.
- **Why it's useful:** a family can see an estimated budget before they travel.

**Part B: recognise an animal from a photo (classification)**
- **Input:** a visitor's photo.
- **Output:** one of ten animals (cat, lion, pig, tiger, tortoise and five dog breeds).
- **What you did:**
  1. Cleaned the images (removed duplicates and near-duplicates).
  2. Built a basic CNN. It memorised the training photos (overfitting) and got 28.8%.
  3. Built an improved CNN with anti-overfitting tricks. It was still poor, at 17.8%, because 339 training photos are too few to learn from scratch.
  4. Used transfer learning: borrowed MobileNetV2, a network already trained on millions of images, and retrained only the top. It got 100% on the test photos.

**The one-sentence version for the viva:** "Part A predicts visit spending from visit details, where a simple linear model worked best. Part B classifies animal photos, where training from scratch failed because there was too little data, and transfer learning solved it."

**What you submitted:** the notebook (code and results), the report (explains the choices) and the video (demonstrates it).

Ready for the first cell? Explain the one that loads the dataset (`pd.read_csv` and `df.head()`).