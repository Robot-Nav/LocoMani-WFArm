"""Portable split WF actor: learned locomotion and a proprioceptive arm head."""
import torch
from torch import nn


def canonical_arm_columns():
    columns=[]
    for start,width,indices in [(18,20,range(12,18)),(78,24,range(16,22)),(150,23,range(16,22)),(228,7,range(7)),(252,7,range(7))]:
        columns.extend(start+frame*width+i for frame in range(3) for i in indices)
    return columns


def arm_feature_columns(full_tcp=False):
    columns=list(range(18))  # angular velocity and gravity histories
    for start,width,indices in [(18,20,range(12,20)),(78,24,range(16,24)),(150,23,range(16,23)),
                                (228,7,range(7)),(249,1,range(1)),(252,7,[2])]:
        columns.extend(start+frame*width+i for frame in range(3) for i in indices)
    if full_tcp:
        columns.extend(252+frame*7+i for frame in range(3) for i in [0,1,3,4,5,6])
    return columns


class WorkspaceActor(nn.Module):
    """Keep arm actions independent of horizontal commands and wheel/leg state.

    World-height feedback, gravity, arm state, targets and their histories
    remain available. The base head can learn arm-dependent balance in PPO.
    Both heads are neural networks; inference contains no IK or teacher.
    """
    def __init__(self,base,full_tcp=False,body_velocity=False):
        super().__init__()
        if body_velocity:
            from wf_velocity_estimator import VelocityBody
            base=VelocityBody(base)
        self.base=base
        columns=arm_feature_columns(full_tcp)
        self.register_buffer('feature_indices',torch.tensor(columns,dtype=torch.long))
        self.register_buffer('feature_scale',torch.ones(len(columns)))
        self.register_buffer('feature_bias',torch.zeros(len(columns)))
        self.arm=nn.Sequential(nn.Linear(len(columns),256),nn.ELU(),nn.Linear(256,256),nn.ELU(),
                               nn.Linear(256,128),nn.ELU(),nn.Linear(128,7),nn.Tanh())

    def forward(self,normalized_observation):
        features=normalized_observation[:,self.feature_indices]*self.feature_scale+self.feature_bias
        return torch.cat((self.base(normalized_observation)[:,:16],self.arm(features)),dim=-1)


class ResidualWorkspaceActor(WorkspaceActor):
    """A learned local arm servo, represented in the existing absolute actions."""
    def __init__(self,base,full_tcp=True,body_velocity=False):
        if not full_tcp:raise ValueError('Residual arm control requires complete TCP feedback')
        super().__init__(base,full_tcp=True,body_velocity=body_velocity)
        self.register_buffer('arm_joint_indices',torch.arange(70,76,dtype=torch.long))
        self.register_buffer('arm_input_scale',torch.ones(6))
        self.register_buffer('arm_input_bias',torch.zeros(6))
        self.register_buffer('arm_action_scale',torch.ones(6))
        self.register_buffer('arm_action_offset',torch.zeros(6))
        self.register_buffer('arm_delta_scale',torch.full((6,),.2))

    def forward(self,normalized_observation):
        features=normalized_observation[:,self.feature_indices]*self.feature_scale+self.feature_bias
        correction=self.arm(features)
        return self.compose(normalized_observation,correction)

    def compose(self,normalized_observation,correction):
        current=normalized_observation[:,self.arm_joint_indices]*self.arm_input_scale+self.arm_input_bias
        desired=current+correction[:,:6]*self.arm_delta_scale
        absolute=((desired-self.arm_action_offset)/self.arm_action_scale).clamp(-1.,1.)
        return torch.cat((self.base(normalized_observation)[:,:16],absolute,correction[:,6:7]),dim=-1)


class FeedbackWorkspaceActor(ResidualWorkspaceActor):
    """Expose the actual Cartesian error to the learned local correction."""
    def __init__(self,base,full_tcp=True,body_velocity=False):
        super().__init__(base,full_tcp,body_velocity)
        self.arm[0]=nn.Linear(len(self.feature_indices)+18,256)
        self.register_buffer('arm_pose_indices',torch.tensor(list(range(228,249))+list(range(252,273)),dtype=torch.long))
        self.register_buffer('arm_pose_scale',torch.ones(42))
        self.register_buffer('arm_pose_bias',torch.zeros(42))
        mask=[0. if (228<=i<249 and (i-228)%7>=3) or (252<=i<273 and (i-252)%7>=3) else 1. for i in self.feature_indices.tolist()]
        self.register_buffer('arm_feature_mask',torch.tensor(mask))

    def forward(self,normalized_observation):
        features=(normalized_observation[:,self.feature_indices]*self.feature_scale+self.feature_bias)*self.arm_feature_mask
        pose=normalized_observation[:,self.arm_pose_indices]*self.arm_pose_scale+self.arm_pose_bias
        target=pose[:,:21].reshape(-1,3,7);actual=pose[:,21:].reshape(-1,3,7)
        a=target[:,:,3:];b=torch.cat((actual[:,:,3:4],-actual[:,:,4:]),dim=-1)
        w=a[:,:,:1]*b[:,:,:1]-(a[:,:,1:]*b[:,:,1:]).sum(-1,keepdim=True)
        v=a[:,:,:1]*b[:,:,1:]+b[:,:,:1]*a[:,:,1:]+torch.cross(a[:,:,1:],b[:,:,1:],dim=-1)
        v=torch.where(w<0,-v,v);length=v.norm(p=2,dim=-1,keepdim=True)
        rotation=v*(2*torch.atan2(length,w.abs())/length.clamp_min(1e-9))
        error=torch.cat((target[:,:,:3]-actual[:,:,:3],rotation),dim=-1).reshape(-1,18)
        return self.compose(normalized_observation,self.arm(torch.cat((features,error),dim=-1)))


class JointGoalWorkspaceActor(FeedbackWorkspaceActor):
    """Track a continuous kinematic goal with learned motor-level compensation."""
    def __init__(self,base,full_tcp=True,body_velocity=False):
        super().__init__(base,full_tcp,body_velocity)
        self.register_buffer('arm_reference_indices',torch.arange(212,218,dtype=torch.long))
        self.register_buffer('arm_reference_input_scale',torch.ones(6))
        self.register_buffer('arm_reference_input_bias',torch.zeros(6))
        self.arm_delta_scale.fill_(.5)

    def compose(self,normalized_observation,correction):
        encoded=normalized_observation[:,self.arm_reference_indices]*self.arm_reference_input_scale+self.arm_reference_input_bias
        nominal=encoded*self.arm_action_scale+self.arm_action_offset
        desired=nominal+correction[:,:6]*self.arm_delta_scale
        absolute=((desired-self.arm_action_offset)/self.arm_action_scale).clamp(-1.,1.)
        return torch.cat((self.base(normalized_observation)[:,:16],absolute,correction[:,6:7]),dim=-1)


def export_workspace_onnx(policy,normalizer,path):
    """Export a composite actor without the stock exporter's Sequential indexing."""
    import copy
    from pathlib import Path
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    network=nn.Sequential(copy.deepcopy(normalizer),copy.deepcopy(policy.actor)).cpu().eval()
    torch.onnx.export(network,torch.zeros(1,273),str(path),export_params=True,opset_version=17,
        input_names=['obs'],output_names=['actions'],dynamic_axes={'obs':{0:'batch'},'actions':{0:'batch'}},dynamo=False)
