# Assume each finger and palm is a 3d box
# check whether a point is in that box or not using Signed Distance Function (SDF)
import torch

class GripperCollisionDetector:
    def __init__(
        self,
        finger_length=0.06,
        finger_thickness=0.01,
        palm_thickness=0.01,
        height=0.02,
        approach_dist=0.03,
        collision_thresh=0.05,
        empty_thresh=0.01
    ):
        self.finger_length: float = finger_length
        self.height: float = height
        self.finger_thickness: float = finger_thickness
        self.palm_thickness: float = palm_thickness
        self.approach_dist: float = approach_dist
        self.collision_thresh: float = collision_thresh
        self.empty_thresh: float = empty_thresh

    @torch.no_grad()
    def get_gripper_collision_volume(self, grasp_widths: torch.Tensor) -> torch.Tensor:
        """Calculate gripper total 3D total volume."""
        outer_width = grasp_widths + 2 * self.finger_thickness # [num_candidates,] 
        palm_volume = outer_width * self.finger_thickness * self.height # [num_candidates,] 
        approach_volume = outer_width * self.approach_dist * self.height # [num_candidates,] 
        fingers_volume = 2 * self.finger_length * self.finger_thickness * self.height # float scalar
        collision_volume = fingers_volume + palm_volume + approach_volume # [num_candidates,] 
        return collision_volume

    @torch.no_grad()
    def detect(
            self, 
            gripper_points: torch.Tensor,
            grasp_widths: torch.Tensor,
            grasp_depths: torch.Tensor,
        ) -> torch.Tensor:
        """
        Detect collision and empty gripper (no points inside gripper swept volume)
        
        Parameters
        ----------
        gripper_points: [num_candidates, num_points, 3] tensor
            Object points in gripper coordinates.
        grasp_width: [num_candidates,] tensor
            Predicted width for each candidate from graspnet
        grasp_depth: [num_candidates,] tensor
            Predicted depth for each candidate from graspnet
        
        Returns
        -------
        out:
            Boolean tensor of shape (num_candidates,).
            True means the candidate passes both collision and empty grasp checking.        
        """
        x = gripper_points[:,:,0] # [num_candidates, num_points]
        y = gripper_points[:,:,1] # [num_candidates, num_points]
        z = gripper_points[:,:,2] # [num_candidates, num_points]
        half_width = grasp_widths.unsqueeze(dim=1) / 2 # [num_candidates, 1]
        finger_front = grasp_depths.unsqueeze(dim=1) # [num_candidates, 1]
        finger_back = finger_front - self.finger_length 

        # check boundaries
        within_height = z.abs() < (self.height / 2)
        within_finger_length = (x > finger_back) & (x < finger_front)
        within_outer_width = (y > -half_width - self.finger_thickness) & (y < half_width + self.finger_thickness)
        
        # check gripper collision
        left_finger_mask = ( # [num_candidates, num_points,] dtype : torch.bool
            within_height & within_finger_length
            & (y < -half_width)
            & (y > -half_width - self.finger_thickness)
        )
        right_finger_mask = ( # [num_candidates, num_points,] dtype : torch.bool
            within_height & within_finger_length
            & (y > half_width)
            & (y < half_width + self.finger_thickness)
        )
        palm_mask = ( # [num_candidates, num_points,] dtype : torch.bool
            within_height & within_outer_width
            & (x <= finger_back)
            & (x > finger_back - self.palm_thickness)
        )

        # check approach collision
        approach_mask = ( # [num_candidates, num_points,] dtype : torch.bool
            within_height & within_outer_width
            & (x < finger_back - self.palm_thickness)
            & (x > finger_back - self.palm_thickness - self.approach_dist)
        )
        """Check if there is any collision with gripper"""
        # Combine all collision regions
        collision_mask = ( # [num_candidates, num_points,] dtype : torch.bool
            left_finger_mask | right_finger_mask | palm_mask | approach_mask
        )
        num_collision_points = collision_mask.sum(dim=-1) # [num_candidates,] dtype: torch.int
        collision_volume = self.get_gripper_collision_volume(grasp_widths) # [num_candidates,] dtype: torch.flaot
        collision_ratio = num_collision_points / (collision_volume + 1e-8) # [num_candidates,] dtype: torch.flaot
        passes_collision_check = collision_ratio <= self.collision_thresh

        """Check if none of points are in gripper swept volume"""
        inner_mask = (
            within_height & within_finger_length
            & (y > -half_width)
            & (y < half_width)
        )
        num_inner_points = inner_mask.sum(dim=-1)
        inner_volume = grasp_widths * self.finger_length * self.height # [num_candidates,]    
        inner_ratio = num_inner_points / (inner_volume + 1e-8)
        passes_empty_check = inner_ratio >= self.empty_thresh
        valid = passes_collision_check & passes_empty_check
        return valid