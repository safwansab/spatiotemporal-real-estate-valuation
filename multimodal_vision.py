from PIL import Image, ImageStat, ImageFilter
import numpy as np


def evaluate_property_image(image_path: str) -> dict:
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        gray = rgb.convert("L")
        hsv = rgb.convert("HSV")

        # 1. Lighting & brightness (0 - 100)
        brightness = (ImageStat.Stat(gray).mean[0] / 255.0) * 100.0

        # 2. Tonal contrast (0 - 100)
        contrast = min(100.0, (ImageStat.Stat(gray).stddev[0] / 75.0) * 100.0)

        # 3. Structural & architectural sharpness (0 - 100)
        edges = gray.filter(ImageFilter.FIND_EDGES)
        sharpness = min(100.0, (ImageStat.Stat(edges).mean[0] / 38.0) * 100.0)

        # 4. Color vibrancy / finish quality from HSV saturation (0 - 100)
        sat_channel = np.array(hsv)[:, :, 1]
        vibrancy = min(100.0, (float(np.mean(sat_channel)) / 120.0) * 100.0)

        # Penalize underexposed/dark interiors or washed-out overexposure
        lighting_score = max(0.0, 100.0 - abs(brightness - 58.0) * 1.45)

        # Weighted composite condition score (0 - 100)
        score = round(
            0.30 * lighting_score
            + 0.25 * contrast
            + 0.25 * sharpness
            + 0.20 * vibrancy,
            1,
        )

        if score >= 76:
            tier = "Luxury / Newly Renovated"
            multiplier = 1.10
            summary = (
                "Modern architectural finish with balanced natural lighting, crisp structural lines, "
                "and well-maintained surfaces. Commands a +10% valuation premium."
            )
        elif score >= 60:
            tier = "Well-Maintained / Move-In Ready"
            multiplier = 1.03
            summary = (
                "Clean, bright interior/exterior presentation with solid upkeep and good natural light. "
                "Requires no immediate structural repairs (+3% adjustment)."
            )
        elif score >= 45:
            tier = "Standard / Average Condition"
            multiplier = 0.97
            summary = (
                "Moderate lighting and surface wear typical of an older lived-in property. "
                "Minor cosmetic updates could improve resale value (-3% adjustment)."
            )
        else:
            tier = "Needs Renovation / Fixer-Upper"
            multiplier = 0.88
            summary = (
                "Dim lighting, low surface contrast, or visible wear suggesting aging finishes "
                "and renovation requirements (-12% valuation discount)."
            )

        details = [
            f"Lighting quality: {'Bright & well-lit' if brightness >= 52 else 'Low / dim lighting'} ({round(brightness, 1)}%)",
            f"Surface & finish clarity: {'Crisp architectural detail' if sharpness >= 45 else 'Soft / weathered surfaces'} ({round(sharpness, 1)}%)",
            f"Color & material vibrancy: {'Rich modern tones' if vibrancy >= 35 else 'Muted / aged tones'} ({round(vibrancy, 1)}%)",
        ]

        return {
            "condition_tier": tier,
            "score": score,
            "multiplier": multiplier,
            "summary": summary,
            "details": details,
            "metrics": {
                "brightness": round(brightness, 1),
                "contrast": round(contrast, 1),
                "sharpness": round(sharpness, 1),
                "vibrancy": round(vibrancy, 1),
            },
        }