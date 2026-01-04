import pytest
import numpy as np
from core.vectors.vector_2d import Vector2D, dot, cross, distance, lerp


class TestVector2DInitialization:
    def test_default_initialization(self):
        v = Vector2D()
        assert v.x == 0.0
        assert v.y == 0.0

    def test_parameterized_initialization(self):
        v = Vector2D(3.5, 4.2)
        assert v.x == 3.5
        assert v.y == 4.2

    def test_integer_to_float_conversion(self):
        v = Vector2D(3, 4)
        assert isinstance(v.x, float)
        assert isinstance(v.y, float)
        assert v.x == 3.0
        assert v.y == 4.0


class TestVector2DArithmeticOperators:
    def test_addition(self):
        v1 = Vector2D(1, 2)
        v2 = Vector2D(3, 4)
        result = v1 + v2
        assert result.x == 4
        assert result.y == 6

    def test_subtraction(self):
        v1 = Vector2D(5, 7)
        v2 = Vector2D(2, 3)
        result = v1 - v2
        assert result.x == 3
        assert result.y == 4

    def test_scalar_multiplication(self):
        v = Vector2D(2, 3)
        result = v * 3
        assert result.x == 6
        assert result.y == 9

    def test_reverse_scalar_multiplication(self):
        v = Vector2D(2, 3)
        result = 3 * v
        assert result.x == 6
        assert result.y == 9

    def test_scalar_division(self):
        v = Vector2D(6, 9)
        result = v / 3
        assert result.x == 2
        assert result.y == 3

    def test_division_by_zero_raises_error(self):
        v = Vector2D(1, 2)
        with pytest.raises(ValueError, match="Cannot divide by zero"):
            v / 0

    def test_negation(self):
        v = Vector2D(3, -4)
        result = -v
        assert result.x == -3
        assert result.y == 4


class TestVector2DInPlaceOperators:
    def test_in_place_addition(self):
        v1 = Vector2D(1, 2)
        v2 = Vector2D(3, 4)
        v1 += v2
        assert v1.x == 4
        assert v1.y == 6

    def test_in_place_subtraction(self):
        v1 = Vector2D(5, 7)
        v2 = Vector2D(2, 3)
        v1 -= v2
        assert v1.x == 3
        assert v1.y == 4

    def test_in_place_multiplication(self):
        v = Vector2D(2, 3)
        v *= 3
        assert v.x == 6
        assert v.y == 9

    def test_in_place_division(self):
        v = Vector2D(6, 9)
        v /= 3
        assert v.x == 2
        assert v.y == 3

    def test_in_place_division_by_zero_raises_error(self):
        v = Vector2D(1, 2)
        with pytest.raises(ValueError, match="Cannot divide by zero"):
            v /= 0


class TestVector2DComparison:
    def test_equality_same_values(self):
        v1 = Vector2D(1, 2)
        v2 = Vector2D(1, 2)
        assert v1 == v2

    def test_equality_different_values(self):
        v1 = Vector2D(1, 2)
        v2 = Vector2D(3, 4)
        assert not (v1 == v2)

    def test_equality_with_float_tolerance(self):
        v1 = Vector2D(1.0, 2.0)
        v2 = Vector2D(1.0 + 1e-10, 2.0 + 1e-10)
        assert v1 == v2

    def test_inequality(self):
        v1 = Vector2D(1, 2)
        v2 = Vector2D(3, 4)
        assert v1 != v2

    def test_inequality_same_values(self):
        v1 = Vector2D(1, 2)
        v2 = Vector2D(1, 2)
        assert not (v1 != v2)


class TestVector2DDotAndCross:
    def test_dot_product(self):
        v1 = Vector2D(1, 2)
        v2 = Vector2D(3, 4)
        assert v1.dot(v2) == 11

    def test_dot_product_orthogonal(self):
        v1 = Vector2D(1, 0)
        v2 = Vector2D(0, 1)
        assert v1.dot(v2) == 0

    def test_cross_product(self):
        v1 = Vector2D(1, 2)
        v2 = Vector2D(3, 4)
        assert v1.cross(v2) == -2

    def test_cross_product_parallel(self):
        v1 = Vector2D(2, 4)
        v2 = Vector2D(1, 2)
        assert abs(v1.cross(v2)) < 1e-10


class TestVector2DLength:
    def test_length_squared(self):
        v = Vector2D(3, 4)
        assert v.length_squared() == 25

    def test_length(self):
        v = Vector2D(3, 4)
        assert v.length() == 5

    def test_length_zero_vector(self):
        v = Vector2D(0, 0)
        assert v.length() == 0


class TestVector2DNormalization:
    def test_normalize_modifies_vector(self):
        v = Vector2D(3, 4)
        result = v.normalize()
        assert result is v
        assert abs(v.length() - 1.0) < 1e-9
        assert abs(v.x - 0.6) < 1e-9
        assert abs(v.y - 0.8) < 1e-9

    def test_normalize_zero_vector(self):
        v = Vector2D(0, 0)
        v.normalize()
        assert v.x == 0
        assert v.y == 0

    def test_normalized_returns_new_vector(self):
        v = Vector2D(3, 4)
        result = v.normalized()
        assert result is not v
        assert abs(result.length() - 1.0) < 1e-9
        assert v.x == 3
        assert v.y == 4

    def test_normalized_zero_vector(self):
        v = Vector2D(0, 0)
        result = v.normalized()
        assert result.x == 0
        assert result.y == 0


class TestVector2DDistance:
    def test_distance_to(self):
        v1 = Vector2D(0, 0)
        v2 = Vector2D(3, 4)
        assert v1.distance_to(v2) == 5

    def test_distance_square_to(self):
        v1 = Vector2D(0, 0)
        v2 = Vector2D(3, 4)
        assert v1.distance_square_to(v2) == 25

    def test_distance_same_point(self):
        v1 = Vector2D(5, 5)
        v2 = Vector2D(5, 5)
        assert v1.distance_to(v2) == 0


class TestVector2DAngleOperations:
    def test_angle_to_90_degrees(self):
        v1 = Vector2D(1, 0)
        v2 = Vector2D(0, 1)
        angle = v1.angle_to(v2)
        assert abs(angle - np.pi / 2) < 1e-9

    def test_angle_to_negative_90_degrees(self):
        v1 = Vector2D(0, 1)
        v2 = Vector2D(1, 0)
        angle = v1.angle_to(v2)
        assert abs(angle + np.pi / 2) < 1e-9

    def test_rotate_modifies_vector(self):
        v = Vector2D(1, 0)
        result = v.rotate(np.pi / 2)
        assert result is v
        assert abs(v.x) < 1e-9
        assert abs(v.y - 1) < 1e-9

    def test_rotated_returns_new_vector(self):
        v = Vector2D(1, 0)
        result = v.rotated(np.pi / 2)
        assert result is not v
        assert abs(result.x) < 1e-9
        assert abs(result.y - 1) < 1e-9
        assert v.x == 1
        assert v.y == 0

    def test_rotate_180_degrees(self):
        v = Vector2D(1, 1)
        v.rotate(np.pi)
        assert abs(v.x + 1) < 1e-9
        assert abs(v.y + 1) < 1e-9


class TestVector2DPerpendicular:
    def test_perpendicular(self):
        v = Vector2D(1, 0)
        perp = v.perpendicular()
        assert perp.x == 0
        assert perp.y == 1

    def test_perpendicular_is_orthogonal(self):
        v = Vector2D(3, 4)
        perp = v.perpendicular()
        assert abs(v.dot(perp)) < 1e-9


class TestVector2DProjection:
    def test_project_onto(self):
        v1 = Vector2D(3, 4)
        v2 = Vector2D(1, 0)
        proj = v1.project_onto(v2)
        assert proj.x == 3
        assert proj.y == 0

    def test_project_onto_zero_vector(self):
        v1 = Vector2D(3, 4)
        v2 = Vector2D(0, 0)
        proj = v1.project_onto(v2)
        assert proj.x == 0
        assert proj.y == 0


class TestVector2DReflection:
    def test_reflect_modifies_vector(self):
        v = Vector2D(1, 1)
        normal = Vector2D(0, 1)
        result = v.reflect(normal)
        assert result is v
        assert abs(v.x - 1) < 1e-9
        assert abs(v.y + 1) < 1e-9

    def test_reflected_returns_new_vector(self):
        v = Vector2D(1, 1)
        normal = Vector2D(0, 1)
        result = v.reflected(normal)
        assert result is not v
        assert abs(result.x - 1) < 1e-9
        assert abs(result.y + 1) < 1e-9
        assert v.x == 1
        assert v.y == 1

    def test_reflect_horizontal_surface(self):
        v = Vector2D(1, -1)
        normal = Vector2D(0, 1)
        result = v.reflected(normal)
        assert abs(result.x - 1) < 1e-9
        assert abs(result.y - 1) < 1e-9


class TestVector2DLerp:
    def test_lerp_start(self):
        v1 = Vector2D(0, 0)
        v2 = Vector2D(10, 10)
        result = v1.lerp(v2, 0)
        assert result.x == 0
        assert result.y == 0

    def test_lerp_end(self):
        v1 = Vector2D(0, 0)
        v2 = Vector2D(10, 10)
        result = v1.lerp(v2, 1)
        assert result.x == 10
        assert result.y == 10

    def test_lerp_middle(self):
        v1 = Vector2D(0, 0)
        v2 = Vector2D(10, 10)
        result = v1.lerp(v2, 0.5)
        assert result.x == 5
        assert result.y == 5


class TestVector2DClampLerp:
    def test_clamp_lerp_within_max(self):
        v = Vector2D(3, 4)
        result = v.clamp_lerp(10)
        assert result is v
        assert v.x == 3
        assert v.y == 4

    def test_clamp_lerp_exceeds_max(self):
        v = Vector2D(3, 4)
        result = v.clamp_lerp(2.5)
        assert result is v
        assert abs(v.length() - 2.5) < 1e-9


class TestVector2DUtilityMethods:
    def test_copy(self):
        v1 = Vector2D(3, 4)
        v2 = v1.copy()
        assert v2 is not v1
        assert v2.x == v1.x
        assert v2.y == v1.y

    def test_to_tuple(self):
        v = Vector2D(3.5, 4.7)
        result = v.to_tuple()
        assert result == (3.5, 4.7)

    def test_to_int_tuple(self):
        v = Vector2D(3.7, 4.2)
        result = v.to_int_tuple()
        assert result == (3, 4)

    def test_to_numpy(self):
        v = Vector2D(3, 4)
        result = v.to_numpy()
        assert isinstance(result, np.ndarray)
        assert result[0] == 3
        assert result[1] == 4


class TestVector2DStaticMethods:
    def test_from_angle_default_length(self):
        v = Vector2D.from_angle(0)
        assert abs(v.x - 1) < 1e-9
        assert abs(v.y) < 1e-9

    def test_from_angle_custom_length(self):
        v = Vector2D.from_angle(np.pi / 2, 5)
        assert abs(v.x) < 1e-9
        assert abs(v.y - 5) < 1e-9

    def test_zero(self):
        v = Vector2D.zero()
        assert v.x == 0
        assert v.y == 0

    def test_one(self):
        v = Vector2D.one()
        assert v.x == 1
        assert v.y == 1

    def test_up(self):
        v = Vector2D.up()
        assert v.x == 0
        assert v.y == -1

    def test_down(self):
        v = Vector2D.down()
        assert v.x == 0
        assert v.y == 1

    def test_left(self):
        v = Vector2D.left()
        assert v.x == -1
        assert v.y == 0

    def test_right(self):
        v = Vector2D.right()
        assert v.x == 1
        assert v.y == 0


class TestVector2DStringRepresentation:
    def test_repr(self):
        v = Vector2D(3.14159, 2.71828)
        result = repr(v)
        assert "Vector2D" in result
        assert "3.1416" in result
        assert "2.7183" in result

    def test_str(self):
        v = Vector2D(3.14159, 2.71828)
        result = str(v)
        assert result.startswith("(")
        assert result.endswith(")")
        assert "3.1416" in result
        assert "2.7183" in result


class TestModuleLevelFunctions:
    def test_dot_function(self):
        v1 = Vector2D(1, 2)
        v2 = Vector2D(3, 4)
        assert dot(v1, v2) == 11

    def test_cross_function(self):
        v1 = Vector2D(1, 2)
        v2 = Vector2D(3, 4)
        assert cross(v1, v2) == -2

    def test_distance_function(self):
        v1 = Vector2D(0, 0)
        v2 = Vector2D(3, 4)
        assert distance(v1, v2) == 5

    def test_lerp_function(self):
        v1 = Vector2D(0, 0)
        v2 = Vector2D(10, 10)
        result = lerp(v1, v2, 0.5)
        assert result.x == 5
        assert result.y == 5


class TestEdgeCases:
    def test_very_small_vector_normalization(self):
        v = Vector2D(1e-11, 1e-11)
        v.normalize()
        assert v.x == 1e-11
        assert v.y == 1e-11

    def test_large_numbers(self):
        v1 = Vector2D(1e10, 1e10)
        v2 = Vector2D(2e10, 2e10)
        result = v1 + v2
        assert result.x == 3e10
        assert result.y == 3e10

    def test_negative_values(self):
        v = Vector2D(-3, -4)
        assert v.length() == 5
