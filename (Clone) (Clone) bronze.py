import dlt
from pyspark.sql import functions as F
from pyspark.sql import types as T

# 1. Define the exact internal structure for ONE recipe
# We use Double for times and rating to avoid BIGINT vs DOUBLE conflicts
RECIPE_STRUCT = T.StructType([
    T.StructField("Contient", T.StringType()),
    T.StructField("Country_State", T.StringType()),
    T.StructField("URL", T.StringType()),
    T.StructField("cook_time", T.DoubleType()),
    T.StructField("cuisine", T.StringType()),
    T.StructField("description", T.StringType()),
    T.StructField("ingredients", T.ArrayType(T.StringType())),
    T.StructField("instructions", T.ArrayType(T.StringType())),
    T.StructField("nutrients", T.StructType([
        T.StructField("calories", T.StringType()),
        T.StructField("carbohydrateContent", T.StringType()),
        T.StructField("cholesterolContent", T.StringType()),
        T.StructField("fatContent", T.StringType()),
        T.StructField("fiberContent", T.StringType()),
        T.StructField("proteinContent", T.StringType()),
        T.StructField("saturatedFatContent", T.StringType()),
        T.StructField("sodiumContent", T.StringType()),
        T.StructField("sugarContent", T.StringType()),
        T.StructField("unsaturatedFatContent", T.StringType()),
    ])),
    T.StructField("prep_time", T.DoubleType()),
    T.StructField("rating", T.DoubleType()),
    T.StructField("serves", T.StringType()),
    T.StructField("title", T.StringType()),
    T.StructField("total_time", T.DoubleType())
])

SOURCE_PATH = "/Volumes/kusha_solutions/ssj_json/raw_json_files/US_recipes (1).json"

@dlt.table(name="bronze_us_recipes")
def bronze_us_recipes():
    # 2. Get the column names (0, 1, 2...)
    # We do a sample read first just to get the column names
    temp_df = spark.read.option("multiline", "true").json(SOURCE_PATH)
    recipe_ids = temp_df.columns

    # 3. Define the full schema for the whole file
    # Every recipe ID column must use the RECIPE_STRUCT
    full_schema = T.StructType([T.StructField(cid, RECIPE_STRUCT) for cid in recipe_ids])

    # 4. Read again with the strict schema
    raw_df = (
        spark.read
        .option("multiline", "true")
        .schema(full_schema) 
        .json(SOURCE_PATH)
    )

    # 5. Create map and explode (this will work now because all types match)
    map_col = F.create_map(*[
        item for col_name in recipe_ids 
        for item in [F.lit(col_name), F.col(f"`{col_name}`")]
    ])

    exploded_df = raw_df.select(F.explode(map_col).alias("recipe_id", "recipe"))

    return exploded_df.select(
        "recipe_id",
        F.col("recipe.*") # Flattens everything inside the recipe struct
    )