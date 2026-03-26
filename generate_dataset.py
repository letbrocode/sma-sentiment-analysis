"""
generate_dataset.py — Creates a synthetic product-tweet dataset for SMA analysis.
Run once:  python generate_dataset.py
Outputs:   data/tweets.csv
"""

import csv
import os
import random
from datetime import datetime, timedelta

# ── Product definitions ──────────────────────────────────────────────────────
PRODUCTS = {
    "iPhone 16": {
        "positive": [
            "Absolutely love my new iPhone 16! The camera quality is insane 📸🔥",
            "iPhone 16 battery life is amazing, lasts all day without any issues!",
            "Best phone I've ever owned. iPhone 16 is a game changer! ⭐",
            "The display on the iPhone 16 is gorgeous, colors are so vivid!",
            "Switched to iPhone 16 and I'm never going back. Incredible device!",
            "iPhone 16 performance is buttery smooth, no lag whatsoever 🚀",
            "The new iPhone 16 design is sleek and premium, worth every penny",
            "Love the dynamic island on iPhone 16, so useful for multitasking!",
            "iPhone 16 night mode photos look absolutely professional 😍",
            "This phone is a masterpiece. Apple really outdid themselves with iPhone 16",
            "Face ID on iPhone 16 is lightning fast, unlocks in milliseconds!",
            "The speakers on iPhone 16 are surprisingly loud and clear 🔊",
            "iPhone 16 is the best purchase I made this year, highly recommend!",
            "The titanium build on the iPhone 16 feels so premium in hand",
            "iOS on iPhone 16 is flawless, everything just works perfectly",
        ],
        "negative": [
            "iPhone 16 is way too overpriced for what it offers. Disappointed 😤",
            "My iPhone 16 keeps overheating during normal use, not acceptable!",
            "Worst battery experience on iPhone 16, barely lasts half a day",
            "iPhone 16 feels like a minor upgrade from 15, waste of money",
            "The charging speed on iPhone 16 is embarrassingly slow in 2026",
            "iPhone 16 screen cracked on the first drop, so much for durability",
            "Can't believe Apple removed that feature in iPhone 16. So annoying!",
            "iPhone 16 signal reception is terrible, keeps dropping calls 📵",
            "Regret buying iPhone 16, should've gone with Samsung instead",
            "The price-to-value ratio on iPhone 16 is absolutely ridiculous",
        ],
        "neutral": [
            "Just got the iPhone 16, setting it up now. We'll see how it goes",
            "iPhone 16 seems okay so far, nothing mind-blowing though",
            "Comparing iPhone 16 specs with other phones in this price range",
            "iPhone 16 has a new chip but everyday performance feels similar",
            "Anyone else using iPhone 16? What cases do you recommend?",
            "iPhone 16 unboxing video is up on my channel, link in bio",
            "The iPhone 16 comes in some interesting color options this year",
        ],
    },
    "Samsung Galaxy S25": {
        "positive": [
            "Samsung Galaxy S25 is absolutely phenomenal! Best Android phone ever 🔥",
            "The AI features on Galaxy S25 are mind-blowing, so futuristic!",
            "Galaxy S25 camera is incredible, even better than the iPhone honestly",
            "Love how customizable the Samsung Galaxy S25 is, Android FTW!",
            "Galaxy S25 Ultra zoom is insane, I can photograph the moon! 🌙",
            "Samsung really nailed it with the S25, performance is top tier",
            "The S-Pen on Galaxy S25 Ultra is a productivity beast 📝",
            "Galaxy S25 screen is the best display I've ever seen on a phone",
            "One UI on Galaxy S25 is so smooth and feature-rich, loving it!",
            "Samsung Galaxy S25 fast charging is incredibly quick, 0-100 in no time",
            "The Galaxy S25 build quality is fantastic, feels super premium",
            "DeX mode on Galaxy S25 makes it a legit laptop replacement 💻",
            "Galaxy S25 photo editing AI is like having Photoshop in your pocket",
            "Best decision switching to Galaxy S25, this phone is a beast! 💪",
        ],
        "negative": [
            "Galaxy S25 bloatware is ridiculous, so many pre-installed apps 😡",
            "Samsung Galaxy S25 gets really hot when gaming, uncomfortable to hold",
            "Disappointed with Galaxy S25 battery, expected much better for the price",
            "Galaxy S25 One UI is buggy, apps keep crashing randomly",
            "The Galaxy S25 is too heavy and bulky, hard to use one-handed",
            "Samsung's update promises are empty, Galaxy S25 still on old patch",
            "Galaxy S25 fingerprint scanner is unreliable, fails half the time",
            "Not worth the upgrade from S24 to Galaxy S25, very incremental",
            "Galaxy S25 ads in the UI are so annoying, paid $1000 for ads?!",
        ],
        "neutral": [
            "Galaxy S25 just arrived, first impressions coming soon",
            "Thinking about getting the Samsung Galaxy S25, any thoughts?",
            "Galaxy S25 vs iPhone 16 comparison post coming tomorrow",
            "The Samsung Galaxy S25 has some interesting AI features worth exploring",
            "Setting up my new Galaxy S25, data transfer is taking a while",
            "Galaxy S25 comes with a USB-C cable but no charger in the box",
        ],
    },
    "Sony PlayStation 5": {
        "positive": [
            "PS5 gaming experience is unmatched, the graphics are breathtaking! 🎮",
            "Just played the new exclusive on PS5 and WOW, absolutely stunning!",
            "PS5 DualSense controller haptics are incredible, you can feel everything",
            "Load times on PS5 are basically non-existent, so spoiled now 😂",
            "The PS5 game library is stacked, so many amazing titles to play!",
            "PS5 is worth every single penny, best console I've ever owned ⭐",
            "Ray tracing on PS5 makes games look photorealistic, it's insane",
            "PS5 backwards compatibility is great, playing my old favorites again!",
            "The 3D audio on PS5 with headphones is a game-changer for immersion",
            "PS5 UI is clean and fast, love the activity cards feature",
            "Sony keeps delivering incredible exclusives for PS5, no contest!",
            "PS5 VR2 is an amazing experience, virtual reality done right 🥽",
        ],
        "negative": [
            "PS5 is still impossible to find at retail price, scalpers ruining it 😤",
            "PS5 fan noise is so loud during intensive games, sounds like a jet",
            "Sony's PS5 subscription prices keep going up, getting ridiculous",
            "PS5 storage fills up so fast, had to buy an expensive SSD",
            "The PS5 is too big and ugly, doesn't fit in my entertainment center",
            "PS5 online service keeps going down, can't play with friends 😡",
            "Lack of new PS5 exclusives lately is really disappointing",
            "PS5 controller drift is a real problem, on my 3rd controller now",
            "PS5 game prices at $70 are way too expensive, highway robbery",
        ],
        "neutral": [
            "Debating between PS5 and Xbox, which one should I get?",
            "PS5 got a system update today, downloading it now",
            "Looking for PS5 game recommendations, what are you playing?",
            "PS5 has been sitting idle, need some new games to play",
            "Comparing PS5 vs PC gaming costs over a 5 year period",
            "The PS5 slim design looks better but is it worth upgrading?",
        ],
    },
    "Nike Air Max": {
        "positive": [
            "Nike Air Max are the most comfortable sneakers I've ever worn! 👟🔥",
            "Just copped the new Air Max colorway and they're FIRE 🔥🔥🔥",
            "Nike Air Max cushioning is incredible, feels like walking on clouds",
            "These Air Max are turning heads everywhere I go, so many compliments!",
            "Best running shoes I've owned, Nike Air Max support is excellent",
            "The new Air Max design is clean af, Nike never misses 💯",
            "Air Max comfort level is unmatched, wearing them all day no issues",
            "Nike Air Max durability is impressive, still going strong after a year",
            "Love the retro vibe of the Air Max 90s, classic never dies!",
            "Air Max are worth the investment, quality you can feel in every step",
            "Nike Air Max 97 silver bullet is the best sneaker ever designed 🐐",
            "My Air Max collection is growing, these shoes are addictive! 😂",
        ],
        "negative": [
            "Nike Air Max fell apart after 2 months, terrible quality control 👎",
            "Air Max are way overpriced for what you get, not worth $180+",
            "Got blisters from my new Air Max, needed weeks to break them in",
            "Nike Air Max sizing is inconsistent, had to return twice",
            "The new Air Max design is ugly, what happened Nike? 🤮",
            "Air Max soles wore out super fast on concrete, disappointed",
            "Fake Air Max everywhere, hard to trust online sellers anymore",
            "Nike Air Max are not suitable for wide feet at all, very narrow",
            "Paid full price for Air Max that went on sale a week later, furious",
        ],
        "neutral": [
            "Looking at the new Nike Air Max collection, some interesting designs",
            "Nike Air Max vs Adidas Ultra Boost, which do you prefer?",
            "Air Max just dropped in a new colorway, thoughts?",
            "Trying to decide which Air Max model to buy, too many options",
            "Air Max are popular but are they actually good for running?",
            "Nike Air Max restock happening this weekend apparently",
        ],
    },
    "MacBook Pro M4": {
        "positive": [
            "MacBook Pro M4 is an absolute beast, compiles code in seconds! 💻🚀",
            "The M4 chip is insane, MacBook Pro handles 4K video editing effortlessly",
            "Best laptop I've ever used, MacBook Pro M4 battery lasts forever!",
            "MacBook Pro M4 display is stunning, perfect for design work 🎨",
            "Switched from Windows to MacBook Pro M4 and never looking back!",
            "MacBook Pro M4 runs completely silent even under heavy load, amazing",
            "The trackpad on MacBook Pro is still the best in the industry",
            "MacBook Pro M4 build quality is unmatched, feels incredibly premium",
            "Rendering in Blender on MacBook Pro M4 is blazing fast 🔥",
            "MacBook Pro M4 is the ultimate developer machine, worth every cent",
            "16 hour battery life on MacBook Pro M4 is not a joke, it's real!",
            "The speakers on MacBook Pro are laptop speakers done right 🔊",
            "MacBook Pro M4 + external display setup is my dream workstation",
        ],
        "negative": [
            "MacBook Pro M4 is absurdly expensive, $2500+ for a laptop? 😤",
            "No touchscreen on MacBook Pro in 2026 is embarrassing, come on Apple",
            "MacBook Pro M4 has limited ports, need dongles for everything",
            "The MacBook Pro notch is still there and still annoying",
            "Can't game on MacBook Pro M4, game library is basically non-existent",
            "MacBook Pro repair costs are insane, $800 for a screen replacement",
            "MacBook Pro M4 8GB base model is a joke, should be 16GB minimum",
            "macOS limitations on MacBook Pro are frustrating for power users",
            "MacBook Pro M4 thermals cause keyboard to get uncomfortably warm",
        ],
        "neutral": [
            "MacBook Pro M4 vs Dell XPS, trying to decide which one to get",
            "Just unboxed the MacBook Pro M4, initial thoughts coming soon",
            "MacBook Pro M4 is available in space black, interesting color choice",
            "Anyone using MacBook Pro M4 for machine learning? How's it handle it?",
            "Comparing MacBook Pro M4 configurations, is the upgrade worth it?",
            "MacBook Pro M4 ships with macOS Sequoia, checking out new features",
        ],
    },
}

USERNAMES = [
    "techfan2026", "gadgetguru", "reviewqueen", "digitaldan", "smartbuyer",
    "techsavvy_", "phonelover", "gamerx99", "sneakerhead_", "devlife101",
    "casualuser", "early_adopter", "budgettech", "proreviewer", "daily_driver",
    "techtok_star", "nerdynick", "pixelperfect", "cloudchaser", "byteme_",
    "slayqueen", "vibecheck_", "no_filter", "hotttakes", "real_opinions",
    "just_browsing", "deal_hunter", "unbox_king", "the_upgrader", "spec_nerd",
    "minimalist01", "maximalista", "broke_student", "corp_worker", "side_hustle",
    "weekend_warrior", "night_owl", "morning_grind", "coffee_coder", "gym_n_tech",
]


def generate_dataset(output_path: str = "data/tweets.csv", n_tweets: int = 700):
    """Generate synthetic product-sentiment tweets and write to CSV."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    start_date = datetime(2026, 1, 1)
    end_date = datetime(2026, 3, 25)
    date_range_days = (end_date - start_date).days

    rows = []
    tweet_id = 1000

    for product, sentiments in PRODUCTS.items():
        # Distribute tweets: ~45% positive, ~30% negative, ~25% neutral
        pos_count = int(n_tweets / len(PRODUCTS) * 0.45)
        neg_count = int(n_tweets / len(PRODUCTS) * 0.30)
        neu_count = int(n_tweets / len(PRODUCTS) * 0.25)

        for _ in range(pos_count):
            tweet_id += 1
            rows.append(_make_row(tweet_id, product, sentiments["positive"], start_date, date_range_days))

        for _ in range(neg_count):
            tweet_id += 1
            rows.append(_make_row(tweet_id, product, sentiments["negative"], start_date, date_range_days))

        for _ in range(neu_count):
            tweet_id += 1
            rows.append(_make_row(tweet_id, product, sentiments["neutral"], start_date, date_range_days))

    random.shuffle(rows)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "date", "product", "username", "text", "likes", "retweets"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"✅ Generated {len(rows)} tweets → {output_path}")


def _make_row(tweet_id, product, templates, start_date, date_range_days):
    rand_date = start_date + timedelta(
        days=random.randint(0, date_range_days),
        hours=random.randint(0, 23),
        minutes=random.randint(0, 59),
    )
    return {
        "id": tweet_id,
        "date": rand_date.strftime("%Y-%m-%d %H:%M:%S"),
        "product": product,
        "username": f"@{random.choice(USERNAMES)}",
        "text": random.choice(templates),
        "likes": random.randint(0, 5000),
        "retweets": random.randint(0, 1500),
    }


if __name__ == "__main__":
    generate_dataset()
