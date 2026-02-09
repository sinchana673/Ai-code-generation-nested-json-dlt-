import dlt
from pyspark.sql import functions as F
from pyspark.sql.window import Window  # Added this import to fix the error

# -------------------------------------------------------------------------
# 1. Cuisine Nutrition Summary
# -------------------------------------------------------------------------
@dlt.table(
    name="gold_cuisine_nutrition_stats",
    comment="Average nutritional values grouped by cuisine."
)
def gold_cuisine_nutrition_stats():
    recipes = dlt.read("silver_recipes")
    nutrients = dlt.read("silver_nutrients")
    
    return (
        recipes.join(nutrients, "recipe_id")
        .groupBy("cuisine")
        .agg(
            F.count("recipe_id").alias("total_recipes"),
            F.round(F.avg("calories"), 2).alias("avg_calories"),
            F.round(F.avg("protein_grams"), 2).alias("avg_protein_grams"),
            F.round(F.avg("fat_grams"), 2).alias("avg_fat_grams")
        )
        .filter("total_recipes > 5")
        .orderBy(F.desc("avg_protein_grams"))
    )

# -------------------------------------------------------------------------
# 2. Popular Ingredients by Cuisine (Fixed rank() error)
# -------------------------------------------------------------------------
@dlt.table(
    name="gold_ingredient_popularity",
    comment="Top 10 ingredients used per cuisine type."
)
def gold_ingredient_popularity():
    recipes = dlt.read("silver_recipes").select("recipe_id", "cuisine")
    ingredients = dlt.read("silver_ingredients")
    
    # Define the window logic for ranking
    window_spec = Window.partitionBy("cuisine").orderBy(F.desc("usage_count"))
    
    return (
        recipes.join(ingredients, "recipe_id")
        .groupBy("cuisine", "ingredient")
        .agg(F.count("recipe_id").alias("usage_count"))
        .withColumn("rank", F.rank().over(window_spec))
        .filter("rank <= 10")
    )

# -------------------------------------------------------------------------
# 3. Recipe Complexity Analysis
# -------------------------------------------------------------------------
@dlt.table(
    name="gold_recipe_complexity_analysis",
    comment="Analysis of prep time vs number of steps."
)
def gold_recipe_complexity_analysis():
    recipes = dlt.read("silver_recipes")
    instructions = dlt.read("silver_instructions")
    
    step_counts = instructions.groupBy("recipe_id").agg(F.count("step_number").alias("total_steps"))
    
    return (
        recipes.join(step_counts, "recipe_id")
        .select(
            "recipe_id",
            "cuisine",
            "total_time",
            "total_steps",
            F.when(F.col("total_steps") <= 5, "Simple")
             .when(F.col("total_steps") <= 12, "Medium")
             .otherwise("Complex").alias("complexity_level")
        )
    )

# -------------------------------------------------------------------------
# 4. Top Rated Healthy Picks
# -------------------------------------------------------------------------
@dlt.table(
    name="gold_top_rated_healthy_picks",
    comment="Recommended recipes: High rating, high protein, low sugar."
)
def gold_top_rated_healthy_picks():
    recipes = dlt.read("silver_recipes")
    nutrients = dlt.read("silver_nutrients")
    
    return (
        recipes.join(nutrients, "recipe_id")
        .filter((F.col("rating") >= 4.5) & (F.col("sugar_grams") < 10))
        .select(
            "title",
            "cuisine",
            "rating",
            "calories",
            "protein_grams",
            "url"
        )
        .orderBy(F.desc("rating"), F.desc("protein_grams"))
    )