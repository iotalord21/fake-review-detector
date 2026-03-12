"""
Dataset Generator for Fake Review Detection
============================================
This script generates a realistic synthetic dataset for demonstration.
In production, replace with real datasets:
  - Amazon Reviews: https://nijianmo.github.io/amazon/
  - Yelp Dataset: https://www.yelp.com/dataset
  - FakeReviews Dataset: https://osf.io/tyue9/
"""

import pandas as pd
import numpy as np
import random
import os

random.seed(42)
np.random.seed(42)

# --- Fake review templates (deceptive, often overly positive or generic) ---
FAKE_REVIEWS = [
    "This product is absolutely amazing! Best purchase ever! 5 stars!!!",
    "I love love love this item. Works perfectly. Buy it now!",
    "Incredible product, fast shipping, exceeded all expectations!!!",
    "WOW! Just WOW! Cannot believe how good this is. Perfect in every way.",
    "Best product in its category. I recommend to everyone I know!",
    "Outstanding quality. My whole family loves it. Will buy again!",
    "Totally exceeded my expectations. Worth every penny. 10/10!!!",
    "Amazing deal! So happy with this purchase. Life-changing product!",
    "I bought this as a gift and everyone loved it. Perfect product!",
    "Five stars! This is the best thing I have ever bought online!!",
    "Excellent product. Does exactly what it says. Highly recommend!!!",
    "Perfect. Simply perfect. Could not ask for more from this product.",
    "Absolutely fantastic! Better than I imagined. Will buy again!",
    "This changed my life seriously. Best product ever made. Love it.",
    "Great price great quality great shipping. Everything is great!!!",
    "Wonderful wonderful wonderful product. Tell all your friends!!!",
    "Beyond expectations! Truly incredible. 5 stars is not enough!",
    "Received in perfect condition. Works flawlessly. Very happy!",
    "Superb quality amazing price. Cannot recommend highly enough!",
    "Just got it and already love it. Best decision ever to buy this.",
    "Phenomenal product! Far exceeded all of my many expectations.",
    "Absolutely love this. Bought 3 more for gifts. Perfect product!",
    "Sensational! This product deserves more than 5 stars. Brilliant!",
    "Mind-blowingly good. I tell every single person about this product.",
    "So so so good. Can't imagine life without this now. Buy it!",
    "The packaging was nice and the product works exactly as described.",
    "Bought for my mom and she loves it. Great gift idea. 5 stars!",
    "Top quality materials, fast delivery, perfect product overall!!!",
    "I was skeptical but this blew my mind completely. Highly recommend!",
    "Zero complaints. Perfect product. Amazing seller. Buy this now!",
    "Didn't think it would work this well but it does! Great product!",
    "Way better than expected. Blew me away. Will definitely order again!",
    "Perfect product for the price. Works great. Very very satisfied!",
    "Loved it so much I bought another one as a gift for my friend.",
    "I have tried many similar products and this is by far the best one.",
]

# --- Genuine review templates (mixed sentiment, specific, balanced) ---
GENUINE_REVIEWS = [
    "Works as advertised. Took about a week to arrive. Happy with it overall.",
    "Pretty good for the price. The build quality could be a bit better but it does the job.",
    "I've had this for about 3 months now. Still working well but the battery drains faster than expected.",
    "Solid product. Setup was straightforward. Instructions could be clearer.",
    "Does what it's supposed to do. Nothing fancy, but reliable.",
    "Good quality materials. The color was slightly different than pictured but I don't mind.",
    "Works fine. Arrived on time. Packaging was adequate. No complaints.",
    "Decent product for casual use. Wouldn't recommend it for heavy-duty tasks though.",
    "I like it but it takes some getting used to. The learning curve is real.",
    "Third time buying this. Still a solid product, though they changed the material slightly.",
    "Arrived with minor scratches on the box, but the product itself is in great shape.",
    "Installed it myself with basic tools. Instructions were okay, not great.",
    "Been using it for 2 weeks. So far so good, but I'll update if anything changes.",
    "Not perfect but definitely worth the price. A few minor design quirks.",
    "My husband and I both use this daily. Works well for both of us.",
    "Exactly what I needed for my small kitchen. Not too big, not too small.",
    "It gets the job done. Don't expect miracles but it's reliable.",
    "Good product overall. Wish the cord was a bit longer though.",
    "I had a question and customer service responded within 24 hours. Impressed.",
    "Comfortable to use. My only complaint is the smell when you first open it.",
    "Works great except it makes a slight noise after extended use. Not a dealbreaker.",
    "I returned my first one due to a defect, but the replacement is perfect.",
    "Very lightweight which I appreciate. Doesn't feel cheap despite the price.",
    "It arrived earlier than expected. The quality seems good so far.",
    "Simple to use and effective. My kids figured it out in minutes.",
    "I read all the reviews before buying and I'm glad I did. It's as good as advertised.",
    "The size is just right for what I needed. Fits perfectly in my drawer.",
    "Bought this over a competitor's model and no regrets. Better value.",
    "I've been using it for about a month. Still happy with the purchase.",
    "Good product but the instructions weren't in English which was frustrating.",
    "Took longer than expected to arrive but the product quality is fine.",
    "I like that it's easy to clean. Very practical for everyday use.",
    "Works perfectly for what I need. Would I buy it again? Probably yes.",
    "Nice product. A few small issues but nothing that affects functionality.",
    "Exactly as described. I appreciated the detailed product listing.",
]

def generate_dataset(n_samples=2000, output_path="reviews_dataset.csv"):
    """Generate a balanced fake/genuine review dataset."""
    
    reviews = []
    labels = []
    ratings = []
    
    for _ in range(n_samples // 2):
        # Fake reviews — augment with noise
        base = random.choice(FAKE_REVIEWS)
        # Add random product references
        products = ["phone", "laptop", "headphones", "blender", "watch", "shoes", "camera", "speaker"]
        base = base.replace("product", random.choice(products)) if random.random() > 0.6 else base
        reviews.append(base)
        labels.append(1)  # 1 = Fake
        ratings.append(random.choice([5, 5, 5, 4]))  # Fake reviews skew 5 stars
    
    for _ in range(n_samples // 2):
        # Genuine reviews — augment with noise
        base = random.choice(GENUINE_REVIEWS)
        reviews.append(base)
        labels.append(0)  # 0 = Genuine
        ratings.append(random.choice([1, 2, 3, 4, 5]))  # Genuine reviews distributed
    
    df = pd.DataFrame({
        "review_text": reviews,
        "label": labels,  # 0 = Genuine, 1 = Fake
        "rating": ratings,
    })
    
    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"✅ Dataset saved to {output_path}")
    print(f"   Total samples: {len(df)}")
    print(f"   Fake reviews:    {df['label'].sum()} ({df['label'].mean()*100:.1f}%)")
    print(f"   Genuine reviews: {(1-df['label']).sum()} ({(1-df['label'].mean())*100:.1f}%)")
    
    return df


if __name__ == "__main__":
    df = generate_dataset(
        n_samples=2000,
        output_path=os.path.join(os.path.dirname(__file__), "reviews_dataset.csv")
    )
    print("\nSample rows:")
    print(df.head(5).to_string())
