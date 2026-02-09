import dlt
from pyspark.sql import functions as F

# -------------------------------------------------
# 1. Silver: Master Recipe Table (Trimming & Deduplication)
# -------------------------------------------------
@dlt.table(
    name="silver_recipes",
    comment="Cleaned and deduplicated recipe master table with standardized naming."
)
@dlt.expect_or_drop("valid_recipe_id", "recipe_id IS NOT NULL")
def silver_recipes():
    # Read from the output of your Bronze cell
    df = dlt.read("bronze_us_recipes")

    return (
        df.select(
            F.trim(F.col("recipe_id")).alias("recipe_id"),
            F.trim(F.col("Contient")).alias("continent"),
            F.trim(F.col("Country_State")).alias("country_state"),
            F.trim(F.col("URL")).alias("url"),
            F.upper(F.trim(F.col("cuisine"))).alias("cuisine"), # Standardizing case
            F.trim(F.col("title")).alias("title"),
            F.trim(F.col("description")).alias("description"),
            F.col("rating").cast("double").alias("rating"),
            F.col("prep_time").cast("double").alias("prep_time"),
            F.col("cook_time").cast("double").alias("cook_time"),
            F.col("total_time").cast("double").alias("total_time"),
            F.trim(F.col("serves")).alias("serves"),
            "ingredients",   # Kept as array for downstream explosion
            "instructions",  # Kept as array for downstream explosion
            "nutrients"      # Kept as struct for downstream flattening
        )
        .dropDuplicates(["recipe_id"])
    )

# -------------------------------------------------
# 2. Silver: Ingredients (Flattened & Cleaned)
# -------------------------------------------------
@dlt.table(
    name="silver_ingredients",
    comment="One row per ingredient; handles whitespace and empty strings."
)
def silver_ingredients():
    return (
        dlt.read("silver_recipes")
        .select("recipe_id", F.explode_outer("ingredients").alias("raw_ingredient"))
        .select(
            "recipe_id", 
            F.trim(F.col("raw_ingredient")).alias("ingredient")
        )
        # Remove nulls or empty strings resulting from messy JSON arrays
        .filter("ingredient IS NOT NULL AND ingredient != ''")
        .dropDuplicates(["recipe_id", "ingredient"])
    )

# -------------------------------------------------
# 3. Silver: Instructions (Step-by-Step with Order)
# -------------------------------------------------
@dlt.table(
    name="silver_instructions",
    comment="Instructions split into individual steps with sequence numbers."
)
def silver_instructions():
    return (
        dlt.read("silver_recipes")
        .select(
            "recipe_id",
            F.posexplode_outer("instructions").alias("step_number", "raw_instruction")
        )
        .select(
            "recipe_id",
            "step_number",
            F.trim(F.col("raw_instruction")).alias("instruction")
        )
        .filter("instruction IS NOT NULL AND instruction != ''")
    )

# -------------------------------------------------
# 4. Silver: Nutrients (Fixed Alias Error & Type Casting)
# -------------------------------------------------
@dlt.table(
    name="silver_nutrients",
    comment="Flattened nutrient values with robust string-to-number conversion."
)
def silver_nutrients():
    return (
        dlt.read("silver_recipes")
        .select(
            "recipe_id",
            # We use regexp_extract to get only the numbers (handles "10g" -> "10")
            F.regexp_extract(F.col("nutrients.calories"), r"(\d+\.?\d*)", 1).cast("double").alias("calories"),
            F.regexp_extract(F.col("nutrients.fatContent"), r"(\d+\.?\d*)", 1).cast("double").alias("fat_grams"),
            F.regexp_extract(F.col("nutrients.carbohydrateContent"), r"(\d+\.?\d*)", 1).cast("double").alias("carbs_grams"),
            F.regexp_extract(F.col("nutrients.proteinContent"), r"(\d+\.?\d*)", 1).cast("double").alias("protein_grams"),
            F.regexp_extract(F.col("nutrients.sugarContent"), r"(\d+\.?\d*)", 1).cast("double").alias("sugar_grams"),
            F.regexp_extract(F.col("nutrients.sodiumContent"), r"(\d+\.?\d*)", 1).cast("double").alias("sodium_mg")
        )
        # Check if the columns actually exist in the dataframe after selection
        .filter("calories IS NOT NULL OR fat_grams IS NOT NULL OR carbs_grams IS NOT NULL")
    )