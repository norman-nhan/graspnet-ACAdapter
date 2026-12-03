import torch

class HumanObstructDetector:
    """
    Detect gripper that obstruct human grasp affordance.

    Parameters
    ----------
    finger_length:
        Length of each finger in meters.

    finger_thickness:
        Thickness of each finger and the palm.

    height:
        Gripper height in meters.

    sigma:
        Gaussian proximity scale in meters.
        Larger values penalize affordance points farther away from the gripper.
    """
    def __init__(
        self,
        finger_length=0.06,
        finger_thickness=0.01,
        palm_thickness=0.01,
        height=0.02,
        sigma=0.005
    ):
        self.finger_length = finger_length
        self.finger_thickness = finger_thickness
        self.palm_thickness = palm_thickness
        self.height = height
        self.sigma = sigma
    
    @torch.no_grad()
    def detect(
        self,
        gripper_points,
        aff,
        grasp_widths,
        grasp_depths,
    ):
        """
        Calculate human affordance obstruction for each grasp.

        Parameters
        ----------
        local_points:
            Object points transformed into each candidate's gripper coordinate frame.
            Shape: (num_candidates, num_points, 3)

        aff:
            Human affordance values for the object points.
            Shape: (num_points,)

        grasp_widths:
            Gripper opening widths.
            Shape: (num_candidates,)

        grasp_depths:
            Grasp depths.
            Shape: (num_candidates,)


        Returns
        -------
        costs:
            Human affordance obstruction cost.
            Shape: (num_candidates,)

            0: No obstruction.
            1: Maximum obstruction (approximately).
        """

        # ----------------------------------------------------------
        # Calculate gripper dimensions
        # ----------------------------------------------------------

        half_width = grasp_widths / 2 # [num_candidates,]
        half_height = torch.full_like(input=half_width, fill_value=self.height / 2) # [num_candidates,]
        finger_front = grasp_depths # [num_candidates,]
        finger_back = finger_front - self.finger_length # [num_candidates,]
        left_outer_y = -half_width - self.finger_thickness
        right_outer_y = half_width + self.finger_thickness

        # Construct left finger box
        left_finger_min = self.create_3dbox(finger_back, left_outer_y, -half_height)
        left_finger_max = self.create_3dbox(finger_front, -half_width, half_height)
        
        # Construct right finger box
        right_finger_min = self.create_3dbox(finger_back, half_width, -half_height)
        right_finger_max = self.create_3dbox(finger_front, right_outer_y, half_height)
 
        # Construct palm box
        palm_min = self.create_3dbox(finger_back - self.palm_thickness, left_outer_y, -half_height)
        palm_max = self.create_3dbox(finger_back, right_outer_y, half_height)

        # ----------------------------------------------------------
        # Calculate point-to-gripper distances using Signed Distance Function
        # ----------------------------------------------------------

        left_finger_sdf = self.box_sdf(gripper_points, left_finger_min, left_finger_max)
        right_finger_sdf = self.box_sdf(gripper_points, right_finger_min, right_finger_max)
        palm_sdf = self.box_sdf(gripper_points, palm_min, palm_max)

        # Distance to the closest gripper component.
        gripper_sdf = torch.minimum(
            torch.minimum(left_finger_sdf, right_finger_sdf),
            palm_sdf
        )
        
        # Points inside the gripper are fully obstructed.
        distance_to_gripper = gripper_sdf.clamp_min(0)

        # Calculate soft obstruction
        obstruction = torch.exp(
            -distance_to_gripper.square() / (2 * self.sigma**2)
        )

        # High-affordance points contribute more to the cost.
        weighted_obstruction = obstruction * aff.reshape(1, -1)

        # Normalize by total affordance
        costs = weighted_obstruction.sum(dim=-1) / (aff.sum() + 1e-8)
        return costs

    @staticmethod    
    def create_3dbox(x, y, z):
        """
        Combine XYZ coordinates into batched box corners.

        Input shape:  (num_candidates,)
        Output shape: (num_candidates, 1, 3)
        """
        return torch.stack([x, y, z], dim=-1).unsqueeze(1)

    @staticmethod
    def box_sdf(points, box_min, box_max):
        """
        Calculate signed distances between points and a box.

        Negative: Inside the box.
        Zero:     On the box surface.
        Positive: Outside the box.

        Returns:
            Tensor of shape (num_candidates, num_points).
        """
        box_center = (box_min + box_max) / 2
        box_half_size = (box_max - box_min) / 2

        boundary_distance = (
            (points - box_center).abs() - box_half_size
        )

        outside_distance = boundary_distance.clamp_min(0).norm(dim=-1)

        inside_distance = boundary_distance.amax(dim=-1).clamp_max(0)

        return outside_distance + inside_distance