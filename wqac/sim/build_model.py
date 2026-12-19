"""Build a portable MuJoCo scene from the same physical URDF as Isaac Lab.

No Isaac Sim imports, generated mesh copies, or edits to the source URDF.
"""

from __future__ import annotations

import os
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .robot.robot_spec import load_w2_arm_spec

PHYSICS_DT = 0.00125


def numbers(values):
    return ' '.join(f'{float(v):.12g}' for v in values)


def rpy_matrix(rpy):
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def origin(element):
    o = element.find('origin')
    if o is None:
        return {}
    # URDF RPY uses fixed axes: Rz(yaw) @ Ry(pitch) @ Rx(roll).
    # An explicit quaternion avoids MJCF Euler sequence conventions.
    r, p, y = np.fromstring(o.get('rpy', '0 0 0'), sep=' ') / 2
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return {
        'pos': o.get('xyz', '0 0 0'),
        'quat': numbers(
            [
                cr * cp * cy + sr * sp * sy,
                sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy,
            ]
        ),
    }


def drive_parameters(name, robot):
    if name in robot.WHEEL_JOINTS:
        return 0.0, 2.0, robot.CHASSIS_MOTOR_LIMITS[name][0]
    if name in robot.ARM_JOINTS:
        return 80.0, 5.0, 100.0
    if name in robot.GRIPPER_JOINTS:
        return 200.0, 5.0, 10.0
    if 'calf' in name:
        return 220.0, 10.0, robot.CHASSIS_MOTOR_LIMITS[name][0]
    return 180.0, 8.0, robot.CHASSIS_MOTOR_LIMITS[name][0]


def build_model(output, terrain_heightfield=None, *, robot_spec):
    selected_robot = robot_spec
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    urdf = ET.parse(selected_robot.URDF_PATH).getroot()
    links = {link.get('name'): link for link in urdf.findall('link')}
    joints = urdf.findall('joint')
    children = {}
    for joint in joints:
        children.setdefault(joint.find('parent').get('link'), []).append(joint)

    root = ET.Element('mujoco', model=selected_robot.MODEL_NAME)
    ET.SubElement(root, 'compiler', angle='radian', eulerseq='xyz', autolimits='true', fusestatic='false')
    # Resolve the stiff drives/contact dynamics while preserving 50Hz policy
    # timing. Frozen-policy comparisons at 1.25ms and 0.625ms agree; 5ms
    # introduced spurious wheel acceleration and skid in the WBC transfer.
    ET.SubElement(
        root, 'option', timestep=str(PHYSICS_DT), gravity='0 0 -9.81', integrator='implicitfast', iterations='100'
    )
    defaults = ET.SubElement(root, 'default')
    ET.SubElement(defaults, 'geom', friction='1 0.005 0.0001', condim='3', solref='0.01 1')
    assets = ET.SubElement(root, 'asset')
    ET.SubElement(
        assets,
        'texture',
        name='daylight_sky',
        type='skybox',
        builtin='gradient',
        width='512',
        height='3072',
        rgb1='0.75 0.82 0.89',
        rgb2='0.86 0.90 0.94',
    )
    ET.SubElement(
        assets, 'material', name='floor_mat', rgba='0.18 0.34 0.52 1', specular='0.02', shininess='0.1', reflectance='0'
    )
    visual = ET.SubElement(root, 'visual')
    ET.SubElement(visual, 'headlight', ambient='0.12 0.12 0.12', diffuse='0.2 0.2 0.2', specular='0.02 0.02 0.02')
    ET.SubElement(visual, 'rgba', fog='0.65 0.72 0.80 1')
    ET.SubElement(visual, 'map', fogstart='6', fogend='20')
    world = ET.SubElement(root, 'worldbody')
    ET.SubElement(
        world,
        'light',
        pos='0 -3 5',
        dir='-0.3 0.2 -1',
        directional='true',
        ambient='0.1 0.1 0.1',
        diffuse='0.5 0.5 0.5',
    )
    ET.SubElement(
        world, 'light', pos='-2 3 4', dir='0 0 -1', directional='true', diffuse='0.15 0.15 0.15', castshadow='false'
    )
    if terrain_heightfield is None:
        ET.SubElement(world, 'geom', name='ground', type='plane', size='0 0 0.1', material='floor_mat')
    else:
        with np.load(terrain_heightfield, allow_pickle=False) as surface:
            x, y, height = (surface[k].astype(float) for k in ('x', 'y', 'height'))
        if (
            x.ndim != 1
            or y.ndim != 1
            or len(x) < 2
            or len(y) < 2
            or height.shape != (len(x), len(y))
            or not all(np.isfinite(v).all() for v in (x, y, height))
            or not all(np.all(np.diff(v) > 0) and np.allclose(np.diff(v), np.diff(v).mean(), atol=1e-6) for v in (x, y))
        ):
            raise ValueError('Height field must be a finite regular increasing XY grid')
        z_min = float(height.min())
        z_span = max(float(np.ptp(height)), 1e-5)
        # MuJoCo rows follow Y and columns follow X. Binary values are
        # normalized; the geom Z restores the signed Isaac spawn offset.
        binary = output.with_suffix('.hfield.bin')
        with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as file:
            file.write(np.asarray([len(y), len(x)], dtype='<i4').tobytes())
            file.write(np.asarray((height.T - z_min) / z_span, dtype='<f4').tobytes())
            temporary_heightfield = file.name
        os.replace(temporary_heightfield, binary)
        ET.SubElement(
            assets,
            'hfield',
            name='shared_terrain',
            file=os.path.relpath(binary, output.parent),
            size=numbers([(x[-1] - x[0]) / 2, (y[-1] - y[0]) / 2, z_span, 0.1]),
        )
        ET.SubElement(
            world,
            'geom',
            name='ground',
            type='hfield',
            hfield='shared_terrain',
            material='floor_mat',
            pos=numbers([(x[0] + x[-1]) / 2, (y[0] + y[-1]) / 2, z_min]),
        )
    mesh_names = {}

    def add_geom(body, element, visual, name):
        shape = list(element.find('geometry'))[0]
        attrs = dict(name=name, **origin(element))
        if visual:
            attrs.update(contype='0', conaffinity='0', group='2', density='0')
            color = element.find('material/color')
            attrs['rgba'] = color.get('rgba') if color is not None else '0.65 0.68 0.72 1'
        else:
            # Collision geometry can be shown with viewer group 3.
            attrs.update(group='3', rgba='0.8 0.3 0.2 0.3')
        if shape.tag == 'mesh':
            path = (selected_robot.URDF_PATH.parent / shape.get('filename')).resolve()
            scale = shape.get('scale', '1 1 1')
            key = (str(path), scale)
            if key not in mesh_names:
                mesh_name = f'mesh_{len(mesh_names)}'
                mesh_names[key] = mesh_name
                ET.SubElement(assets, 'mesh', name=mesh_name, file=os.path.relpath(path, output.parent), scale=scale)
            attrs.update(type='mesh', mesh=mesh_names[key])
        elif shape.tag == 'box':
            attrs.update(type='box', size=numbers(np.fromstring(shape.get('size'), sep=' ') / 2))
        elif shape.tag == 'cylinder':
            attrs.update(type='cylinder', size=f'{shape.get("radius")} {float(shape.get("length")) / 2}')
        elif shape.tag == 'sphere':
            attrs.update(type='sphere', size=shape.get('radius'))
        else:
            raise ValueError(f'Unsupported URDF geometry: {shape.tag}')
        ET.SubElement(body, 'geom', **attrs)

    def add_link(parent, name, joint=None):
        attrs = {'name': name}
        if joint is None:
            attrs['pos'] = f'0 0 {selected_robot.INITIAL_BASE_HEIGHT}'
        else:
            attrs.update(origin(joint))
        body = ET.SubElement(parent, 'body', **attrs)
        if joint is None:
            ET.SubElement(body, 'freejoint', name='floating_base')
        elif joint.get('type') != 'fixed':
            limit = joint.find('limit')
            jattrs = dict(
                name=joint.get('name'),
                type='slide' if joint.get('type') == 'prismatic' else 'hinge',
                axis=joint.find('axis').get('xyz'),
                damping='0',
                frictionloss='0',
                armature='0',
            )
            if joint.get('type') != 'continuous':
                jattrs['range'] = f'{limit.get("lower")} {limit.get("upper")}'
            ET.SubElement(body, 'joint', **jattrs)
        link = links[name]
        inertial = link.find('inertial')
        if inertial is not None:
            o = origin(inertial)
            i = inertial.find('inertia')
            tensor = np.array(
                [
                    [float(i.get('ixx')), float(i.get('ixy')), float(i.get('ixz'))],
                    [float(i.get('ixy')), float(i.get('iyy')), float(i.get('iyz'))],
                    [float(i.get('ixz')), float(i.get('iyz')), float(i.get('izz'))],
                ]
            )
            inertia_origin = inertial.find('origin')
            rpy = inertia_origin.get('rpy', '0 0 0') if inertia_origin is not None else '0 0 0'
            rotation = rpy_matrix(np.fromstring(rpy, sep=' '))
            tensor = rotation @ tensor @ rotation.T
            ET.SubElement(
                body,
                'inertial',
                pos=o.get('pos', '0 0 0'),
                mass=inertial.find('mass').get('value'),
                fullinertia=numbers(tensor[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]),
            )
        for tag in ('visual', 'collision'):
            for index, element in enumerate(link.findall(tag)):
                add_geom(body, element, tag == 'visual', f'{name}_{tag}_{index}')
        if name == selected_robot.END_EFFECTOR_BODY:
            ET.SubElement(
                body, 'site', name='tcp', pos=numbers(selected_robot.TCP_OFFSET), size='0.008', rgba='0 1 0 1'
            )
        for child_joint in children.get(name, []):
            add_link(body, child_joint.find('child').get('link'), child_joint)

    add_link(world, selected_robot.BASE_BODY)
    contact = ET.SubElement(root, 'contact')
    for joint in joints:
        ET.SubElement(contact, 'exclude', body1=joint.find('parent').get('link'), body2=joint.find('child').get('link'))
    actuators = ET.SubElement(root, 'actuator')
    motor_limits = getattr(selected_robot, 'CHASSIS_MOTOR_LIMITS', {})
    for name in selected_robot.ALL_JOINTS:
        kp, kd, effort = drive_parameters(name, selected_robot)
        if name in motor_limits:
            effort = motor_limits[name][0]
        attrs = dict(name=name, joint=name, forcerange=f'{-effort} {effort}', kv=str(kd))
        if name in selected_robot.WHEEL_JOINTS:
            ET.SubElement(actuators, 'velocity', **attrs)
        else:
            ET.SubElement(actuators, 'position', kp=str(kp), **attrs)
    ET.indent(root)
    content = '<?xml version="1.0"?>\n' + ET.tostring(root, encoding='unicode') + '\n'
    if output.is_file() and output.read_text() == content:
        return output
    # Concurrent rollouts must never see a partially written scene.
    with tempfile.NamedTemporaryFile(mode='w', dir=output.parent, delete=False) as file:
        file.write(content)
        temporary_path = file.name
    os.replace(temporary_path, output)
    return output


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    selected = load_w2_arm_spec()
    output = args.output or selected.ASSET_DIR / 'mujoco/w2-arm.xml'
    print(build_model(output, robot_spec=selected))
