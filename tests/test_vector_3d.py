import pytest
import numpy as np
from core.vectors.vector_3d import Vector3D, dot, cross, distance, lerp


class TestVector3DInitialization:
    def test_default_initialization(self):
        v = Vector3D()
        assert v.x == 0.0
        assert v.y == 0.0
        assert v.z == 0.0

    def test_parameterized_initialization(self):
        v = Vector3D(1, 2, 3)
        assert v.x == 1.0
        assert v.y == 2.0
        assert v.z == 3.0

    def test_integer_to_float_conversion(self):
        v = Vector3D(1, 2, 3)
        assert isinstance(v.x, float)
        assert isinstance(v.y, float)
        assert isinstance(v.z, float)


class TestVector3DArithmeticOperators:
    def test_addition(self):
        v1 = Vector3D(1, 2, 3)
        v2 = Vector3D(4, 5, 6)
        result = v1 + v2
        assert result.x == 5
        assert result.y == 7
        assert result.z == 9

    def test_subtraction(self):
        v1 = Vector3D(5, 7, 9)
        v2 = Vector3D(1, 2, 3)
        result = v1 - v2
        assert result.x == 4
        assert result.y == 5
        assert result.z == 6

    def test_scalar_multiplication(self):
        v = Vector3D(1, 2, 3)
        result = v * 3
        assert result.x == 3
        assert result.y == 6
        assert result.z == 9

    def test_reverse_scalar_multiplication(self):
        v = Vector3D(1, 2, 3)
        result = 3 * v
        assert result.x == 3
        assert result.y == 6
        assert result.z == 9

    def test_scalar_division(self):
        v = Vector3D(6, 9, 12)
        result = v / 3
        assert result.x == 2
        assert result.y == 3
        assert result.z == 4

    def test_division_by_zero_raises_error(self):
        v = Vector3D(1, 2, 3)
        with pytest.raises(ValueError):
            v / 0

    def test_negation(self):
        v = Vector3D(1, 2, 3)
        result = -v
        assert result.x == -1
        assert result.y == -2
        assert result.z == -3


class TestVector3DInPlaceOperators:
    def test_in_place_addition(self):
        v = Vector3D(1, 2, 3)
        v += Vector3D(3, 4, 5)
        assert v.x == 4
        assert v.y == 6
        assert v.z == 8

    def test_in_place_subtraction(self):
        v = Vector3D(5, 7, 9)
        v -= Vector3D(1, 2, 3)
        assert v.x == 4
        assert v.y == 5
        assert v.z == 6

    def test_in_place_multiplication(self):
        v = Vector3D(2, 3, 4)
        v *= 3
        assert v.x == 6
        assert v.y == 9
        assert v.z == 12

    def test_in_place_division(self):
        v = Vector3D(6, 9, 12)
        v /= 3
        assert v.x == 2
        assert v.y == 3
        assert v.z == 4

    def test_in_place_division_by_zero_raises_error(self):
        v = Vector3D(1, 2, 3)
        with pytest.raises(ValueError):
            v /= 0


class TestVector3DComparison:
    def test_equality_same_values(self):
        v1 = Vector3D(1, 2, 3)
        v2 = Vector3D(1, 2, 3)
        assert v1 == v2

    def test_equality_different_values(self):
        v1 = Vector3D(1, 2, 3)
        v2 = Vector3D(4, 5, 6)
        assert not (v1 == v2)

    def test_equality_with_float_tolerance(self):
        v1 = Vector3D(1.0, 2.0, 3.0)
        v2 = Vector3D(1.0 + 1e-10, 2.0 + 1e-10, 3.0 + 1e-10)
        assert v1 == v2

    def test_inequality(self):
        v1 = Vector3D(1, 2, 3)
        v2 = Vector3D(4, 5, 6)
        assert v1 != v2

    def test_inequality_same_values(self):
        v1 = Vector3D(1, 2, 3)
        v2 = Vector3D(1, 2, 3)
        assert not (v1 != v2)


class TestVector3DDotAndCross:
    def test_dot_product(self):
        v1 = Vector3D(1, 2, 3)
        v2 = Vector3D(4, 5, 6)
        result = v1.dot(v2)
        assert result == 32  # 1*4 + 2*5 + 3*6

    def test_dot_product_orthogonal(self):
        v1 = Vector3D(1, 0, 0)
        v2 = Vector3D(0, 1, 0)
        result = v1.dot(v2)
        assert abs(result) < 1e-10

    def test_cross_product(self):
        v1 = Vector3D(1, 0, 0)
        v2 = Vector3D(0, 1, 0)
        result = v1.cross(v2)
        assert result.x == 0
        assert result.y == 0
        assert result.z == 1

    def test_cross_product_parallel(self):
        v1 = Vector3D(1, 2, 3)
        v2 = Vector3D(2, 4, 6)
        result = v1.cross(v2)
        assert abs(result.x) < 1e-10
        assert abs(result.y) < 1e-10
        assert abs(result.z) < 1e-10

    def test_cross_product_anticommutative(self):
        v1 = Vector3D(1, 2, 3)
        v2 = Vector3D(4, 5, 6)
        result1 = v1.cross(v2)
        result2 = v2.cross(v1)
        assert result1.x == -result2.x
        assert result1.y == -result2.y
        assert result1.z == -result2.z


class TestVector3DLength:
    def test_length_squared(self):
        v = Vector3D(3, 4, 0)
        assert v.length_squared() == 25  # 3^2 + 4^2 + 0^2

    def test_length(self):
        v = Vector3D(3, 4, 0)
        assert v.length() == 5

    def test_length_zero_vector(self):
        v = Vector3D(0, 0, 0)
        assert v.length() == 0


class TestVector3DNormalization:
    def test_normalize_modifies_vector(self):
        v = Vector3D(3, 4, 0)
        v.normalize()
        assert abs(v.length() - 1.0) < 1e-10

    def test_normalize_zero_vector(self):
        v = Vector3D(0, 0, 0)
        v.normalize()
        assert v.x == 0
        assert v.y == 0
        assert v.z == 0

    def test_normalized_returns_new_vector(self):
        v = Vector3D(3, 4, 0)
        original_length = v.length()
        normalized = v.normalized()
        assert v.length() == original_length
        assert abs(normalized.length() - 1.0) < 1e-10

    def test_normalized_zero_vector(self):
        v = Vector3D(0, 0, 0)
        result = v.normalized()
        assert result.x == 0
        assert result.y == 0
        assert result.z == 0


class TestVector3DDistance:
    def test_distance_to(self):
        v1 = Vector3D(0, 0, 0)
        v2 = Vector3D(3, 4, 0)
        assert v1.distance_to(v2) == 5

    def test_distance_square_to(self):
        v1 = Vector3D(0, 0, 0)
        v2 = Vector3D(3, 4, 0)
        assert v1.distance_square_to(v2) == 25

    def test_distance_same_point(self):
        v1 = Vector3D(1, 2, 3)
        v2 = Vector3D(1, 2, 3)
        assert v1.distance_to(v2) == 0


class TestVector3DAngleOperations:
    def test_angle_to_90_degrees(self):
        v1 = Vector3D(1, 0, 0)
        v2 = Vector3D(0, 1, 0)
        angle = v1.angle_to(v2)
        assert abs(angle - np.pi / 2) < 1e-10

    def test_angle_to_180_degrees(self):
        v1 = Vector3D(1, 0, 0)
        v2 = Vector3D(-1, 0, 0)
        angle = v1.angle_to(v2)
        assert abs(angle - np.pi) < 1e-10

    def test_angle_to_same_direction(self):
        v1 = Vector3D(1, 2, 3)
        v2 = Vector3D(2, 4, 6)
        angle = v1.angle_to(v2)
        assert abs(angle) < 1e-10


class TestVector3DRotation:
    def test_rotate_x_modifies_vector(self):
        v = Vector3D(0, 1, 0)
        v.rotate_x(np.pi / 2)
        assert abs(v.x) < 1e-10
        assert abs(v.y) < 1e-10
        assert abs(v.z - 1) < 1e-10

    def test_rotate_y_modifies_vector(self):
        v = Vector3D(1, 0, 0)
        v.rotate_y(np.pi / 2)
        assert abs(v.x) < 1e-10
        assert abs(v.y) < 1e-10
        assert abs(v.z + 1) < 1e-10

    def test_rotate_z_modifies_vector(self):
        v = Vector3D(1, 0, 0)
        v.rotate_z(np.pi / 2)
        assert abs(v.x) < 1e-10
        assert abs(v.y - 1) < 1e-10
        assert abs(v.z) < 1e-10

    def test_rotated_x_returns_new_vector(self):
        v = Vector3D(0, 1, 0)
        original = v.copy()
        rotated = v.rotated_x(np.pi / 2)
        assert v == original
        assert abs(rotated.z - 1) < 1e-10

    def test_rotated_y_returns_new_vector(self):
        v = Vector3D(1, 0, 0)
        original = v.copy()
        rotated = v.rotated_y(np.pi / 2)
        assert v == original
        assert abs(rotated.z + 1) < 1e-10

    def test_rotated_z_returns_new_vector(self):
        v = Vector3D(1, 0, 0)
        original = v.copy()
        rotated = v.rotated_z(np.pi / 2)
        assert v == original
        assert abs(rotated.y - 1) < 1e-10


class TestVector3DProjection:
    def test_project_onto(self):
        v1 = Vector3D(3, 4, 0)
        v2 = Vector3D(1, 0, 0)
        projected = v1.project_onto(v2)
        assert projected.x == 3
        assert projected.y == 0
        assert projected.z == 0

    def test_project_onto_zero_vector(self):
        v1 = Vector3D(3, 4, 5)
        v2 = Vector3D(0, 0, 0)
        projected = v1.project_onto(v2)
        assert projected.x == 0
        assert projected.y == 0
        assert projected.z == 0


class TestVector3DReflection:
    def test_reflect_modifies_vector(self):
        v = Vector3D(1, -1, 0)
        normal = Vector3D(0, 1, 0)
        v.reflect(normal)
        assert v.x == 1
        assert v.y == 1
        assert v.z == 0

    def test_reflected_returns_new_vector(self):
        v = Vector3D(1, -1, 0)
        normal = Vector3D(0, 1, 0)
        original = v.copy()
        reflected = v.reflected(normal)
        assert v == original
        assert reflected.x == 1
        assert reflected.y == 1
        assert reflected.z == 0


class TestVector3DLerp:
    def test_lerp_start(self):
        v1 = Vector3D(0, 0, 0)
        v2 = Vector3D(10, 20, 30)
        result = v1.lerp(v2, 0)
        assert result.x == 0
        assert result.y == 0
        assert result.z == 0

    def test_lerp_end(self):
        v1 = Vector3D(0, 0, 0)
        v2 = Vector3D(10, 20, 30)
        result = v1.lerp(v2, 1)
        assert result.x == 10
        assert result.y == 20
        assert result.z == 30

    def test_lerp_middle(self):
        v1 = Vector3D(0, 0, 0)
        v2 = Vector3D(10, 20, 30)
        result = v1.lerp(v2, 0.5)
        assert result.x == 5
        assert result.y == 10
        assert result.z == 15


class TestVector3DClampLerp:
    def test_clamp_lerp_within_max(self):
        v = Vector3D(3, 4, 0)
        v.clamp_lerp(10)
        assert v.x == 3
        assert v.y == 4
        assert v.z == 0

    def test_clamp_lerp_exceeds_max(self):
        v = Vector3D(3, 4, 0)
        v.clamp_lerp(2.5)
        assert abs(v.length() - 2.5) < 1e-10


class TestVector3DUtilityMethods:
    def test_copy(self):
        v1 = Vector3D(1, 2, 3)
        v2 = v1.copy()
        assert v1 == v2
        v2.x = 10
        assert v1.x == 1

    def test_to_tuple(self):
        v = Vector3D(1, 2, 3)
        result = v.to_tuple()
        assert result == (1.0, 2.0, 3.0)

    def test_to_int_tuple(self):
        v = Vector3D(1.7, 2.3, 3.9)
        result = v.to_int_tuple()
        assert result == (1, 2, 3)

    def test_to_numpy(self):
        v = Vector3D(1, 2, 3)
        arr = v.to_numpy()
        assert isinstance(arr, np.ndarray)
        assert arr[0] == 1
        assert arr[1] == 2
        assert arr[2] == 3


class TestVector3DStaticMethods:
    def test_from_spherical(self):
        v = Vector3D.from_spherical(1.0, np.pi / 2, 0)
        assert abs(v.x - 1) < 1e-10
        assert abs(v.y) < 1e-10
        assert abs(v.z) < 1e-10

    def test_zero(self):
        v = Vector3D.zero()
        assert v.x == 0
        assert v.y == 0
        assert v.z == 0

    def test_one(self):
        v = Vector3D.one()
        assert v.x == 1
        assert v.y == 1
        assert v.z == 1

    def test_up(self):
        v = Vector3D.up()
        assert v.x == 0
        assert v.y == 1
        assert v.z == 0

    def test_down(self):
        v = Vector3D.down()
        assert v.x == 0
        assert v.y == -1
        assert v.z == 0

    def test_left(self):
        v = Vector3D.left()
        assert v.x == -1
        assert v.y == 0
        assert v.z == 0

    def test_right(self):
        v = Vector3D.right()
        assert v.x == 1
        assert v.y == 0
        assert v.z == 0

    def test_forward(self):
        v = Vector3D.forward()
        assert v.x == 0
        assert v.y == 0
        assert v.z == 1

    def test_back(self):
        v = Vector3D.back()
        assert v.x == 0
        assert v.y == 0
        assert v.z == -1


class TestVector3DStringRepresentation:
    def test_repr(self):
        v = Vector3D(1, 2, 3)
        assert repr(v) == "Vector3D(1.0000, 2.0000, 3.0000)"

    def test_str(self):
        v = Vector3D(1, 2, 3)
        assert str(v) == "(1.0000, 2.0000, 3.0000)"


class TestModuleLevelFunctions:
    def test_dot_function(self):
        v1 = Vector3D(1, 2, 3)
        v2 = Vector3D(4, 5, 6)
        result = dot(v1, v2)
        assert result == 32

    def test_cross_function(self):
        v1 = Vector3D(1, 0, 0)
        v2 = Vector3D(0, 1, 0)
        result = cross(v1, v2)
        assert result.z == 1

    def test_distance_function(self):
        v1 = Vector3D(0, 0, 0)
        v2 = Vector3D(3, 4, 0)
        result = distance(v1, v2)
        assert result == 5

    def test_lerp_function(self):
        v1 = Vector3D(0, 0, 0)
        v2 = Vector3D(10, 20, 30)
        result = lerp(v1, v2, 0.5)
        assert result.x == 5
        assert result.y == 10
        assert result.z == 15


class TestEdgeCases:
    def test_very_small_vector_normalization(self):
        v = Vector3D(1e-15, 1e-15, 1e-15)
        v.normalize()
        assert v.x == 1e-15
        assert v.y == 1e-15
        assert v.z == 1e-15

    def test_large_numbers(self):
        v1 = Vector3D(1e10, 2e10, 3e10)
        v2 = Vector3D(1e10, 2e10, 3e10)
        assert v1 == v2

    def test_negative_values(self):
        v = Vector3D(-1, -2, -3)
        assert v.x == -1
        assert v.y == -2
        assert v.z == -3
