from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    mean_radius: float = Field(alias="mean radius", ge=0, allow_inf_nan=False)
    mean_texture: float = Field(alias="mean texture", ge=0, allow_inf_nan=False)
    mean_perimeter: float = Field(alias="mean perimeter", ge=0, allow_inf_nan=False)
    mean_area: float = Field(alias="mean area", ge=0, allow_inf_nan=False)
    mean_smoothness: float = Field(alias="mean smoothness", ge=0, allow_inf_nan=False)
    mean_compactness: float = Field(alias="mean compactness", ge=0, allow_inf_nan=False)
    mean_concavity: float = Field(alias="mean concavity", ge=0, allow_inf_nan=False)
    mean_concave_points: float = Field(
        alias="mean concave points", ge=0, allow_inf_nan=False
    )
    mean_symmetry: float = Field(alias="mean symmetry", ge=0, allow_inf_nan=False)
    mean_fractal_dimension: float = Field(
        alias="mean fractal dimension", ge=0, allow_inf_nan=False
    )
    radius_error: float = Field(alias="radius error", ge=0, allow_inf_nan=False)
    texture_error: float = Field(alias="texture error", ge=0, allow_inf_nan=False)
    perimeter_error: float = Field(alias="perimeter error", ge=0, allow_inf_nan=False)
    area_error: float = Field(alias="area error", ge=0, allow_inf_nan=False)
    smoothness_error: float = Field(alias="smoothness error", ge=0, allow_inf_nan=False)
    compactness_error: float = Field(
        alias="compactness error", ge=0, allow_inf_nan=False
    )
    concavity_error: float = Field(alias="concavity error", ge=0, allow_inf_nan=False)
    concave_points_error: float = Field(
        alias="concave points error", ge=0, allow_inf_nan=False
    )
    symmetry_error: float = Field(alias="symmetry error", ge=0, allow_inf_nan=False)
    fractal_dimension_error: float = Field(
        alias="fractal dimension error", ge=0, allow_inf_nan=False
    )
    worst_radius: float = Field(alias="worst radius", ge=0, allow_inf_nan=False)
    worst_texture: float = Field(alias="worst texture", ge=0, allow_inf_nan=False)
    worst_perimeter: float = Field(alias="worst perimeter", ge=0, allow_inf_nan=False)
    worst_area: float = Field(alias="worst area", ge=0, allow_inf_nan=False)
    worst_smoothness: float = Field(alias="worst smoothness", ge=0, allow_inf_nan=False)
    worst_compactness: float = Field(
        alias="worst compactness", ge=0, allow_inf_nan=False
    )
    worst_concavity: float = Field(alias="worst concavity", ge=0, allow_inf_nan=False)
    worst_concave_points: float = Field(
        alias="worst concave points", ge=0, allow_inf_nan=False
    )
    worst_symmetry: float = Field(alias="worst symmetry", ge=0, allow_inf_nan=False)
    worst_fractal_dimension: float = Field(
        alias="worst fractal dimension", ge=0, allow_inf_nan=False
    )


# #{
#     "predicted_class": 0
#     "class_label": "malignant"
# #}


class ModelResponse(BaseModel):
    predicted_class: int
    class_label: str
