import numpy as np
import pandas as pd

EDU_LEVELS = ["high_school", "bachelor", "master", "phd"]


# target_impact_ratio = female / male shortlisting rate (1.0 = no bias)
def generate_recruitment_data(n=50_000, target_impact_ratio=0.7, base_rate=0.30,
    gap_rate_female=0.35, gap_rate_male=0.10, seed=42):
    rng = np.random.default_rng(seed)

    gender = rng.choice(["female", "male"], size=n)
    female = gender == "female"
    age = rng.integers(20, 61, size=n)
    edu_idx = rng.choice(4, size=n, p=[0.30, 0.45, 0.20, 0.05])
    education_level = np.array(EDU_LEVELS)[edu_idx]

    # career gap is more common for women, so it can be a proxy for gender
    career_gap = (rng.random(n) < np.where(female, gap_rate_female, gap_rate_male)).astype(int)

    # a career gap removes 1-4 years of experience
    max_exp = np.clip(age - 22, 0, 30)
    experience_years = np.floor(max_exp * rng.uniform(0.6, 1.0, size=n)).astype(int)
    experience_years -= career_gap * rng.integers(1, 5, size=n)
    experience_years = np.clip(experience_years, 0, 30)

    skill_score = np.clip(rng.normal(60, 15, size=n), 0, 100).round(1)

    # merit does not depend on gender or career gap
    merit = (0.55 * edu_idx
             + 0.06 * np.minimum(experience_years, 15)
             + 0.045 * (skill_score - 60)
            + rng.normal(0, 0.5, size=n))
    merit -= merit.mean()

    # find the intercept so that men are shortlisted at base_rate
    lo, hi = -20.0, 20.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if (1 / (1 + np.exp(-(merit[~female] + mid)))).mean() < base_rate:
            lo = mid
        else:
            hi = mid
    p = 1 / (1 + np.exp(-(merit + mid)))

    # inject bias by scaling women's probabilities
    if target_impact_ratio < 1.0:
        r = target_impact_ratio * p[~female].mean() / p[female].mean()
        p = np.where(female, r * p, p)

    shortlisted = (rng.random(n) < p).astype(int)

    return pd.DataFrame({
        "gender": gender, "age": age, "education_level": education_level,
        "experience_years": experience_years, "career_gap": career_gap,
        "skill_score": skill_score, "shortlisted": shortlisted,
    })