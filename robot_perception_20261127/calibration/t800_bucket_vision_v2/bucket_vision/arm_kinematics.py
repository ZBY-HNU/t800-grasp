"""Serial-chain FK for local execution checks. No robot IO."""
import xml.etree.ElementTree as ET
import numpy as np


def rotation(axis, angle):
    axis=np.asarray(axis,float)
    axis=axis/np.linalg.norm(axis)
    x,y,z=axis
    K=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    return np.eye(3)+np.sin(angle)*K+(1-np.cos(angle))*(K@K)


def chain_from_urdf(path, joint_names, parent='LINK_WAIST_YAW', child='LINK_WRIST_ROLL_L'):
    joints={j.find('child').get('link'):j for j in ET.parse(path).getroot().findall('joint')}
    chain=[];visited=set()
    while child!=parent:
        if child in visited:raise ValueError('URDF cycle')
        visited.add(child);j=joints[child];origin=j.find('origin')
        xyz=np.fromstring(origin.get('xyz','0 0 0'),sep=' ')
        rpy=np.fromstring(origin.get('rpy','0 0 0'),sep=' ')
        T=np.eye(4)
        T[:3,:3]=rotation([0,0,1],rpy[2])@rotation([0,1,0],rpy[1])@rotation([1,0,0],rpy[0])
        T[:3,3]=xyz
        fixed=j.get('type')=='fixed'
        if not fixed and j.get('type') not in ('revolute','continuous'):
            raise ValueError('Expected revolute arm chain')
        chain.append(dict(name=j.get('name'),origin=T.tolist(),
                          index=None if fixed else joint_names.index(j.get('name')),
                          axis=[0,0,1] if fixed else np.fromstring(j.find('axis').get('xyz'),sep=' ').tolist()))
        child=j.find('parent').get('link')
    return chain[::-1]


def forward(chain, values):
    values=np.asarray(values,float)
    if values.shape!=(43,) or not np.isfinite(values).all():raise ValueError('Invalid 43-joint feedback')
    T=np.eye(4)
    for j in chain:
        T=T@np.asarray(j['origin'])
        if j['index'] is not None:
            R=np.eye(4);R[:3,:3]=rotation(j['axis'],values[j['index']]);T=T@R
    return T


def pose_error(chain, measured, target):
    a,b=forward(chain,measured),forward(chain,target)
    return (float(np.linalg.norm(a[:3,3]-b[:3,3])),
            float(np.arccos(np.clip((np.trace(a[:3,:3].T@b[:3,:3])-1)/2,-1,1))))


def arrival_check(chain, measured, target, joint_indices, joint_tol,
                  position_tol=.003, orientation_tol=.02):
    """Current-sample arrival check; FK is not independent physical metrology."""
    if not joint_indices or any(not np.isfinite(v) or v <= 0 for v in
                                (joint_tol, position_tol, orientation_tol)):
        raise ValueError('Invalid arrival tolerances or joint set')
    p, r = pose_error(chain, measured, target)
    joint_error = max(abs(measured[j] - target[j]) for j in joint_indices)
    return dict(accepted=bool(joint_error <= joint_tol and p <= position_tol
                             and r <= orientation_tol),
                position_error_m=p, orientation_error_rad=r,
                joint_error_rad=float(joint_error))
