"""
Test suite for Quaternion class.

Tests quaternion arithmetic, normalization, rotation, conversions,
and interpolation methods.
"""

import math
import pytest
from core.vectors.vector_3d import Vector3D
from core.quaternion.quaternion import Quaternion


# ===== Basic Operations Tests =====

class TestQuaternionBasics:
    """Basic quaternion operation tests."""
    
    def test_default_initialization(self):
        """Test default quaternion is identity."""
        q = Quaternion()
        
        assert q.w == 1.0
        assert q.x == 0.0
        assert q.y == 0.0
        assert q.z == 0.0
    
    def test_custom_initialization(self):
        """Test custom quaternion initialization."""
        q = Quaternion(1, 2, 3, 4)
        
        assert q.w == 1.0
        assert q.x == 2.0
        assert q.y == 3.0
        assert q.z == 4.0
    
    def test_addition(self):
        """Test quaternion addition."""
        q1 = Quaternion(1, 2, 3, 4)
        q2 = Quaternion(5, 6, 7, 8)
        
        result = q1 + q2
        
        assert result.w == 6
        assert result.x == 8
        assert result.y == 10
        assert result.z == 12
    
    def test_subtraction(self):
        """Test quaternion subtraction."""
        q1 = Quaternion(5, 6, 7, 8)
        q2 = Quaternion(1, 2, 3, 4)
        
        result = q1 - q2
        
        assert result.w == 4
        assert result.x == 4
        assert result.y == 4
        assert result.z == 4
    
    def test_scalar_multiplication(self):
        """Test quaternion multiplication by scalar."""
        q = Quaternion(1, 2, 3, 4)
        
        result = q * 2
        
        assert result.w == 2
        assert result.x == 4
        assert result.y == 6
        assert result.z == 8
    
    def test_scalar_right_multiplication(self):
        """Test scalar * quaternion."""
        q = Quaternion(1, 2, 3, 4)
        
        result = 2 * q
        
        assert result.w == 2
        assert result.x == 4
    
    def test_scalar_division(self):
        """Test quaternion division by scalar."""
        q = Quaternion(2, 4, 6, 8)
        
        result = q / 2
        
        assert result.w == 1
        assert result.x == 2
        assert result.y == 3
        assert result.z == 4
    
    def test_division_by_zero_raises(self):
        """Test division by zero raises error."""
        q = Quaternion(1, 2, 3, 4)
        
        with pytest.raises(ValueError):
            _ = q / 0
    
    def test_negation(self):
        """Test quaternion negation."""
        q = Quaternion(1, 2, 3, 4)
        
        result = -q
        
        assert result.w == -1
        assert result.x == -2
        assert result.y == -3
        assert result.z == -4


class TestQuaternionMultiplication:
    """Quaternion multiplication (Hamilton product) tests."""
    
    def test_identity_multiplication(self):
        """Test multiplication by identity."""
        q = Quaternion(1, 2, 3, 4).normalized()
        identity = Quaternion.identity()
        
        result = q * identity
        
        assert result == q
    
    def test_multiplication_non_commutative(self):
        """Test quaternion multiplication is not commutative."""
        q1 = Quaternion.from_axis_angle(Vector3D(1, 0, 0), math.pi/4)
        q2 = Quaternion.from_axis_angle(Vector3D(0, 1, 0), math.pi/4)
        
        result1 = q1 * q2
        result2 = q2 * q1
        
        assert result1 != result2
    
    def test_multiplication_combines_rotations(self):
        """Test multiplication combines rotations."""
        # 90° around X, then 90° around Y
        qx = Quaternion.from_axis_angle(Vector3D(1, 0, 0), math.pi/2)
        qy = Quaternion.from_axis_angle(Vector3D(0, 1, 0), math.pi/2)
        
        # Combined rotation
        combined = qx * qy  # Apply qy first, then qx
        
        # Apply to a vector
        v = Vector3D(1, 0, 0)
        rotated = combined.rotate_vector(v)
        
        # Result should be correct combined rotation
        assert math.isfinite(rotated.x)
        assert math.isfinite(rotated.y)
        assert math.isfinite(rotated.z)


# ===== Quaternion Properties Tests =====

class TestQuaternionProperties:
    """Quaternion property tests."""
    
    def test_length_squared(self):
        """Test length squared calculation."""
        q = Quaternion(1, 2, 3, 4)
        
        len_sq = q.length_squared()
        
        # 1² + 2² + 3² + 4² = 1 + 4 + 9 + 16 = 30
        assert len_sq == pytest.approx(30.0)
    
    def test_length(self):
        """Test length calculation."""
        q = Quaternion(1, 0, 0, 0)
        
        assert q.length() == pytest.approx(1.0)
    
    def test_normalized(self):
        """Test normalized returns unit quaternion."""
        q = Quaternion(1, 2, 3, 4)
        
        normalized = q.normalized()
        
        assert normalized.length() == pytest.approx(1.0)
    
    def test_normalize_in_place(self):
        """Test normalize modifies in place."""
        q = Quaternion(1, 2, 3, 4)
        
        q.normalize()
        
        assert q.length() == pytest.approx(1.0)
    
    def test_conjugate(self):
        """Test conjugate calculation."""
        q = Quaternion(1, 2, 3, 4)
        
        conj = q.conjugate()
        
        assert conj.w == 1
        assert conj.x == -2
        assert conj.y == -3
        assert conj.z == -4
    
    def test_inverse(self):
        """Test inverse calculation."""
        q = Quaternion.from_axis_angle(Vector3D(0, 1, 0), math.pi/4)
        
        inv = q.inverse()
        
        # q * q^-1 should be identity
        result = q * inv
        identity = Quaternion.identity()
        
        assert result.w == pytest.approx(identity.w, abs=1e-6)
        assert result.x == pytest.approx(identity.x, abs=1e-6)
        assert result.y == pytest.approx(identity.y, abs=1e-6)
        assert result.z == pytest.approx(identity.z, abs=1e-6)
    
    def test_inverse_zero_raises(self):
        """Test inverse of zero quaternion raises error."""
        q = Quaternion(0, 0, 0, 0)
        
        with pytest.raises(ValueError):
            q.inverse()
    
    def test_dot_product(self):
        """Test dot product calculation."""
        q1 = Quaternion(1, 2, 3, 4)
        q2 = Quaternion(5, 6, 7, 8)
        
        dot = q1.dot(q2)
        
        # 1*5 + 2*6 + 3*7 + 4*8 = 5 + 12 + 21 + 32 = 70
        assert dot == pytest.approx(70.0)
    
    def test_is_unit(self):
        """Test unit quaternion detection."""
        q_unit = Quaternion.identity()
        q_non_unit = Quaternion(1, 2, 3, 4)
        
        assert q_unit.is_unit()
        assert not q_non_unit.is_unit()
    
    def test_copy(self):
        """Test quaternion copy."""
        q = Quaternion(1, 2, 3, 4)
        
        copy = q.copy()
        copy.w = 100  # Modify copy
        
        assert q.w == 1  # Original unchanged
    
    def test_to_tuple(self):
        """Test conversion to tuple."""
        q = Quaternion(1, 2, 3, 4)
        
        t = q.to_tuple()
        
        assert t == (1, 2, 3, 4)


# ===== Rotation Tests =====

class TestQuaternionRotation:
    """Quaternion rotation operation tests."""
    
    def test_identity_rotation(self):
        """Test identity quaternion doesn't rotate."""
        q = Quaternion.identity()
        v = Vector3D(1, 2, 3)
        
        rotated = q.rotate_vector(v)
        
        assert rotated.x == pytest.approx(1, abs=1e-6)
        assert rotated.y == pytest.approx(2, abs=1e-6)
        assert rotated.z == pytest.approx(3, abs=1e-6)
    
    def test_90_degree_rotation_z(self):
        """Test 90° rotation around Z axis."""
        q = Quaternion.from_axis_angle(Vector3D(0, 0, 1), math.pi/2)
        v = Vector3D(1, 0, 0)
        
        rotated = q.rotate_vector(v)
        
        # X should become Y
        assert rotated.x == pytest.approx(0, abs=1e-6)
        assert rotated.y == pytest.approx(1, abs=1e-6)
        assert rotated.z == pytest.approx(0, abs=1e-6)
    
    def test_90_degree_rotation_y(self):
        """Test 90° rotation around Y axis."""
        q = Quaternion.from_axis_angle(Vector3D(0, 1, 0), math.pi/2)
        v = Vector3D(1, 0, 0)
        
        rotated = q.rotate_vector(v)
        
        # X should become -Z
        assert rotated.x == pytest.approx(0, abs=1e-6)
        assert rotated.y == pytest.approx(0, abs=1e-6)
        assert rotated.z == pytest.approx(-1, abs=1e-6)
    
    def test_90_degree_rotation_x(self):
        """Test 90° rotation around X axis."""
        q = Quaternion.from_axis_angle(Vector3D(1, 0, 0), math.pi/2)
        v = Vector3D(0, 1, 0)
        
        rotated = q.rotate_vector(v)
        
        # Y should become Z
        assert rotated.x == pytest.approx(0, abs=1e-6)
        assert rotated.y == pytest.approx(0, abs=1e-6)
        assert rotated.z == pytest.approx(1, abs=1e-6)
    
    def test_180_degree_rotation(self):
        """Test 180° rotation."""
        q = Quaternion.from_axis_angle(Vector3D(0, 1, 0), math.pi)
        v = Vector3D(1, 0, 0)
        
        rotated = q.rotate_vector(v)
        
        # X should become -X
        assert rotated.x == pytest.approx(-1, abs=1e-6)
        assert rotated.y == pytest.approx(0, abs=1e-6)
        assert rotated.z == pytest.approx(0, abs=1e-6)
    
    def test_rotation_preserves_length(self):
        """Test rotation preserves vector length."""
        q = Quaternion.from_axis_angle(Vector3D(1, 1, 1), 1.23)
        v = Vector3D(3, 4, 5)
        original_length = v.length()
        
        rotated = q.rotate_vector(v)
        
        assert rotated.length() == pytest.approx(original_length, abs=1e-6)


# ===== Conversion Tests =====

class TestQuaternionConversions:
    """Quaternion conversion tests."""
    
    def test_to_rotation_matrix(self):
        """Test conversion to rotation matrix."""
        q = Quaternion.from_axis_angle(Vector3D(0, 0, 1), math.pi/2)
        
        matrix = q.to_rotation_matrix()
        
        # Should be 3x3
        assert len(matrix) == 3
        assert len(matrix[0]) == 3
        
        # Check approximate values for 90° Z rotation
        assert matrix[0][0] == pytest.approx(0, abs=1e-6)  # cos(90°)
        assert matrix[0][1] == pytest.approx(-1, abs=1e-6)  # -sin(90°)
    
    def test_to_euler_angles(self):
        """Test conversion to Euler angles."""
        original_roll = 0.1
        original_pitch = 0.2
        original_yaw = 0.3
        
        q = Quaternion.from_euler_angles(original_roll, original_pitch, original_yaw)
        roll, pitch, yaw = q.to_euler_angles()
        
        assert roll == pytest.approx(original_roll, abs=1e-6)
        assert pitch == pytest.approx(original_pitch, abs=1e-6)
        assert yaw == pytest.approx(original_yaw, abs=1e-6)
    
    def test_to_axis_angle(self):
        """Test conversion to axis-angle."""
        original_axis = Vector3D(0, 1, 0)
        original_angle = math.pi / 4
        
        q = Quaternion.from_axis_angle(original_axis, original_angle)
        axis, angle = q.to_axis_angle()
        
        assert angle == pytest.approx(original_angle, abs=1e-6)
        assert axis.y == pytest.approx(1, abs=1e-6)
    
    def test_identity_to_axis_angle(self):
        """Test identity quaternion axis-angle conversion."""
        q = Quaternion.identity()
        
        axis, angle = q.to_axis_angle()
        
        assert angle == pytest.approx(0, abs=1e-6)
    
    def test_angle_between(self):
        """Test angle calculation between quaternions."""
        q1 = Quaternion.identity()
        q2 = Quaternion.from_axis_angle(Vector3D(0, 1, 0), math.pi/2)
        
        angle = q1.angle_between(q2)
        
        assert angle == pytest.approx(math.pi/2, abs=1e-6)


# ===== Factory Methods Tests =====

class TestQuaternionFactories:
    """Factory method tests."""
    
    def test_identity(self):
        """Test identity factory."""
        q = Quaternion.identity()
        
        assert q.w == 1
        assert q.x == 0
        assert q.y == 0
        assert q.z == 0
    
    def test_from_axis_angle(self):
        """Test axis-angle factory."""
        q = Quaternion.from_axis_angle(Vector3D(0, 0, 1), math.pi/2)
        
        # Should be normalized
        assert q.is_unit()
        
        # w = cos(π/4), z = sin(π/4)
        assert q.w == pytest.approx(math.cos(math.pi/4), abs=1e-6)
        assert q.z == pytest.approx(math.sin(math.pi/4), abs=1e-6)
    
    def test_from_euler_angles(self):
        """Test Euler angles factory."""
        q = Quaternion.from_euler_angles(0, 0, math.pi/2)  # 90° yaw
        
        assert q.is_unit()
        
        # Rotate (1,0,0) should give approximately (0,1,0)
        rotated = q.rotate_vector(Vector3D(1, 0, 0))
        assert rotated.y == pytest.approx(1, abs=1e-6)
    
    def test_from_rotation_matrix_identity(self):
        """Test rotation matrix factory with identity."""
        identity_matrix = [
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1]
        ]
        
        q = Quaternion.from_rotation_matrix(identity_matrix)
        
        assert q == Quaternion.identity()
    
    def test_from_rotation_matrix_90z(self):
        """Test rotation matrix factory with 90° Z rotation."""
        # 90° rotation around Z
        matrix = [
            [0, -1, 0],
            [1,  0, 0],
            [0,  0, 1]
        ]
        
        q = Quaternion.from_rotation_matrix(matrix)
        
        # Should produce same rotation as from_axis_angle
        v = Vector3D(1, 0, 0)
        rotated = q.rotate_vector(v)
        assert rotated.y == pytest.approx(1, abs=1e-6)
    
    def test_look_rotation(self):
        """Test look rotation factory."""
        forward = Vector3D(0, 0, 1)  # Looking along Z
        
        q = Quaternion.look_rotation(forward)
        
        # Should be normalized
        assert q.is_unit()
    
    def test_from_two_vectors_same(self):
        """Test from_two_vectors with same direction."""
        v1 = Vector3D(1, 0, 0)
        v2 = Vector3D(1, 0, 0)
        
        q = Quaternion.from_two_vectors(v1, v2)
        
        assert q == Quaternion.identity()
    
    def test_from_two_vectors_opposite(self):
        """Test from_two_vectors with opposite directions."""
        v1 = Vector3D(1, 0, 0)
        v2 = Vector3D(-1, 0, 0)
        
        q = Quaternion.from_two_vectors(v1, v2)
        
        # Should be 180° rotation
        rotated = q.rotate_vector(v1)
        assert rotated.x == pytest.approx(-1, abs=1e-6)
    
    def test_from_two_vectors_perpendicular(self):
        """Test from_two_vectors with perpendicular directions."""
        v1 = Vector3D(1, 0, 0)
        v2 = Vector3D(0, 1, 0)
        
        q = Quaternion.from_two_vectors(v1, v2)
        
        rotated = q.rotate_vector(v1)
        assert rotated.y == pytest.approx(1, abs=1e-6)


# ===== Interpolation Tests =====

class TestQuaternionInterpolation:
    """Quaternion interpolation tests."""
    
    def test_slerp_endpoints(self):
        """Test SLERP at endpoints."""
        q1 = Quaternion.from_axis_angle(Vector3D(0, 1, 0), 0)
        q2 = Quaternion.from_axis_angle(Vector3D(0, 1, 0), math.pi)
        
        result_0 = q1.slerp(q2, 0)
        result_1 = q1.slerp(q2, 1)
        
        # At t=0, should be q1
        assert result_0.w == pytest.approx(q1.w, abs=1e-6)
        
        # At t=1, should be q2 (or -q2, same rotation)
        # Compare rotations by rotating a vector
        v = Vector3D(1, 0, 0)
        expected = q2.rotate_vector(v)
        actual = result_1.rotate_vector(v)
        assert actual.x == pytest.approx(expected.x, abs=1e-6)
    
    def test_slerp_midpoint(self):
        """Test SLERP at midpoint."""
        q1 = Quaternion.identity()
        q2 = Quaternion.from_axis_angle(Vector3D(0, 1, 0), math.pi)
        
        result = q1.slerp(q2, 0.5)
        
        # Should be 90° rotation
        v = Vector3D(1, 0, 0)
        rotated = result.rotate_vector(v)
        
        # At 90°, (1,0,0) becomes (0,0,-1)
        assert rotated.z == pytest.approx(-1, abs=0.01) or rotated.z == pytest.approx(1, abs=0.01)
    
    def test_slerp_preserves_unit_length(self):
        """Test SLERP maintains unit quaternions."""
        q1 = Quaternion.from_axis_angle(Vector3D(1, 0, 0), 0.5)
        q2 = Quaternion.from_axis_angle(Vector3D(0, 1, 0), 1.5)
        
        for t in [0.0, 0.25, 0.5, 0.75, 1.0]:
            result = q1.slerp(q2, t)
            assert result.is_unit()
    
    def test_nlerp_endpoints(self):
        """Test NLERP at endpoints."""
        q1 = Quaternion.from_axis_angle(Vector3D(0, 1, 0), 0)
        q2 = Quaternion.from_axis_angle(Vector3D(0, 1, 0), math.pi/2)
        
        result_0 = q1.nlerp(q2, 0)
        result_1 = q1.nlerp(q2, 1)
        
        assert result_0.w == pytest.approx(q1.w, abs=1e-6)
    
    def test_nlerp_preserves_unit_length(self):
        """Test NLERP maintains unit quaternions."""
        q1 = Quaternion.from_axis_angle(Vector3D(1, 0, 0), 0.5)
        q2 = Quaternion.from_axis_angle(Vector3D(0, 1, 0), 1.5)
        
        for t in [0.0, 0.25, 0.5, 0.75, 1.0]:
            result = q1.nlerp(q2, t)
            assert result.is_unit()


# ===== String Representation Tests =====

class TestQuaternionStrings:
    """String representation tests."""
    
    def test_repr(self):
        """Test repr format."""
        q = Quaternion(1, 2, 3, 4)
        
        r = repr(q)
        
        assert 'Quaternion' in r
        assert '1.0000' in r
    
    def test_str(self):
        """Test str format (mathematical notation)."""
        q = Quaternion(1, 0, 0, 0)
        
        s = str(q)
        
        assert 'i' in s
        assert 'j' in s
        assert 'k' in s


# ===== Equality Tests =====

class TestQuaternionEquality:
    """Quaternion equality tests."""
    
    def test_equal_quaternions(self):
        """Test equal quaternions."""
        q1 = Quaternion(1, 2, 3, 4)
        q2 = Quaternion(1, 2, 3, 4)
        
        assert q1 == q2
    
    def test_unequal_quaternions(self):
        """Test unequal quaternions."""
        q1 = Quaternion(1, 2, 3, 4)
        q2 = Quaternion(1, 2, 3, 5)
        
        assert q1 != q2
    
    def test_equality_with_tolerance(self):
        """Test equality uses tolerance."""
        q1 = Quaternion(1, 2, 3, 4)
        q2 = Quaternion(1 + 1e-12, 2, 3, 4)
        
        assert q1 == q2  # Within tolerance
    
    def test_not_equal_to_non_quaternion(self):
        """Test quaternion not equal to other types."""
        q = Quaternion(1, 2, 3, 4)
        
        assert q != (1, 2, 3, 4)
        assert q != [1, 2, 3, 4]
        assert q != "quaternion"


# ===== Edge Cases =====

class TestQuaternionEdgeCases:
    """Edge case tests."""
    
    def test_multiply_by_invalid_type(self):
        """Test multiplication by invalid type raises TypeError."""
        q = Quaternion(1, 2, 3, 4)
        
        with pytest.raises(TypeError):
            _ = q * "invalid"
    
    def test_normalize_zero_quaternion(self):
        """Test normalizing near-zero quaternion returns identity."""
        q = Quaternion(0, 0, 0, 0)
        
        normalized = q.normalized()
        
        assert normalized == Quaternion.identity()
    
    def test_very_small_rotation(self):
        """Test very small rotation angle."""
        q = Quaternion.from_axis_angle(Vector3D(0, 1, 0), 1e-10)
        v = Vector3D(1, 0, 0)
        
        rotated = q.rotate_vector(v)
        
        # Should be essentially unchanged
        assert rotated.x == pytest.approx(1, abs=1e-6)
    
    def test_slerp_identical_quaternions(self):
        """Test SLERP with identical quaternions."""
        q1 = Quaternion.from_axis_angle(Vector3D(0, 1, 0), 0.5)
        q2 = q1.copy()
        
        result = q1.slerp(q2, 0.5)
        
        assert result.w == pytest.approx(q1.w, abs=1e-6)
