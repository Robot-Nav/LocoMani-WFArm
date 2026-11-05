"""Deployable body-velocity features learned from proprioception only."""
import torch
from torch import nn


def gripper_observation_indices():
    """All finger sensor/action channels in the three deployable frames."""
    return [index for frame in range(3) for index in
            (36+20*frame,37+20*frame,100+24*frame,101+24*frame,
             172+23*frame,249+frame)]


def base_proprioception_indices():
    """Real base sensors and prior base actions; planned arm goals are not sensors."""
    return (list(range(18))
        +[18+20*f+i for f in range(3) for i in range(12)]
        +[78+24*f+i for f in range(3) for i in range(16)]
        +[150+23*f+i for f in range(3) for i in range(16)])


def lock_base_proprioception(body,validate=False):
    """One learned base head using base feedback and base motion commands.

    This does not prescribe a gait or actuator target. The arm head keeps its
    targets/sensors, and its physical reactions remain visible in base sensors.
    """
    base=base_proprioception_indices();allowed=set(base+list(range(219,228)))
    removed=[i for i in range(273) if i not in allowed]
    local=[i for i,index in enumerate(body.proprio_indices.tolist()) if index not in base]
    layers=[(body.core[0],removed),(body.estimator[0],local)]
    if body.wheel_precision is not None:layers.append((body.wheel_precision[0],removed))
    for layer,indices in layers:
        if validate and torch.count_nonzero(layer.weight[:,indices]):
            raise ValueError('Base proprioceptive checkpoint contains arm/goal input weights')
        with torch.no_grad():layer.weight[:,indices]=0
        def mask(gradient,indices=tuple(indices)):
            result=gradient.clone();result[:,list(indices)]=0;return result
        if layer.weight.requires_grad:layer.weight.register_hook(mask)


def lock_gripper_independence(body, validate=False):
    """Constrain only spurious finger-to-base connections, including training.

    Physical reactions still enter via the IMU, legs, wheels and arm sensors.
    The separate arm head retains every finger input and its motor output.
    """
    columns=gripper_observation_indices()
    local=[i for i,index in enumerate(body.proprio_indices.tolist()) if index in columns]
    layers=[(body.core[0],columns),(body.estimator[0],local)]
    if body.wheel_precision is not None:layers.append((body.wheel_precision[0],columns))
    for layer,indices in layers:
        if validate and torch.count_nonzero(layer.weight[:,indices]):
            raise ValueError('Gripper-independent checkpoint contains finger-to-base weights')
        with torch.no_grad():layer.weight[:,indices]=0
        # Build on the actual gradient device; modules can move after creation.
        def mask(gradient, indices=tuple(indices)):
            result=gradient.clone();result[:,list(indices)]=0;return result
        if layer.weight.requires_grad:layer.weight.register_hook(mask)


class VelocityBody(nn.Module):
    """Preserve the old mean initially; learn to use estimated tracking error.

    The observer excludes command/pose-target channels. Simulator velocities
    are supervision labels during training and never inputs to this module.
    """
    def __init__(self,core):
        super().__init__()
        first=core[0];self.observation_dim=first.in_features
        if self.observation_dim!=273:raise ValueError('Velocity observer requires the deployable 273-input policy')
        self.velocity_feature_scale=1.
        expanded=nn.Linear(first.in_features+3,first.out_features,device=first.weight.device,dtype=first.weight.dtype)
        with torch.no_grad():
            expanded.weight.zero_();expanded.weight[:,:first.in_features]=first.weight
            expanded.bias.copy_(first.bias)
        core[0]=expanded;self.core=core
        indices=list(range(219))+list(range(252,273))
        self.register_buffer('proprio_indices',torch.tensor(indices,dtype=torch.long))
        self.register_buffer('command_scale',torch.ones(2))
        self.register_buffer('command_bias',torch.zeros(2))
        self.estimator=nn.Sequential(nn.Linear(len(indices),128),nn.ELU(),nn.Linear(128,64),nn.ELU(),nn.Linear(64,3))
        nn.init.zeros_(self.estimator[-1].weight);nn.init.zeros_(self.estimator[-1].bias)
        self.wheel_precision=None

    def enable_wheel_precision(self):
        """Add a zero-initialized neural correction to four wheel logits only."""
        if self.wheel_precision is not None:
            return
        if not isinstance(self.core[-1],nn.Tanh):
            raise ValueError('Wheel logit refinement requires a tanh-bounded core')
        first=self.core[0]
        self.wheel_precision=nn.Sequential(nn.Linear(self.observation_dim,64),nn.ReLU(),
            nn.Linear(64,32),nn.ReLU(),nn.Linear(32,4)).to(device=first.weight.device,dtype=first.weight.dtype)
        nn.init.zeros_(self.wheel_precision[-1].weight)
        nn.init.zeros_(self.wheel_precision[-1].bias)

    @torch.jit.export
    def estimate(self,observation):
        return self.estimator(observation[:,self.proprio_indices])

    def forward(self,observation):
        velocity=self.estimate(observation)
        commands=observation[:,225:227]*self.command_scale+self.command_bias
        error=torch.cat((commands-velocity[:,:2],velocity[:,2:3]),dim=-1)
        features=torch.cat((observation,error*self.velocity_feature_scale),dim=-1)
        if self.wheel_precision is None:
            return self.core(features)
        logits=features
        for index,layer in enumerate(self.core):
            if index<len(self.core)-1:
                logits=layer(logits)
        logits=torch.cat((logits[:,:12],logits[:,12:16]+self.wheel_precision(observation),logits[:,16:]),dim=-1)
        return torch.tanh(logits)


def expand_velocity_actor_state(saved,template):
    """Lift a frozen legacy actor into the observer architecture without a mean change."""
    if 'base.proprio_indices' not in template:return saved
    if 'base.core.0.weight' in saved:return saved
    result={key:value.clone() for key,value in template.items()}
    for key,value in saved.items():
        name='base.core.'+key.removeprefix('base.') if key.startswith('base.') else key
        if name=='base.core.0.weight':value=torch.nn.functional.pad(value,(0,3))
        if name not in result or result[name].shape!=value.shape:raise ValueError(f'Incompatible observer initialization: {name}')
        result[name]=value.clone()
    return result


def configure_wheel_reference(actor,saved_actor_state):
    """A frozen reference must restore its own architecture, not the student's."""
    required=any(key.startswith('base.wheel_precision.') for key in saved_actor_state)
    if required:
        actor.base.enable_wheel_precision()
    elif getattr(getattr(actor,'base',None),'wheel_precision',None) is not None:
        actor.base.wheel_precision=None
