#!/usr/bin/env python3
"""Read-only capture of raw stereo images, dToF and stationary head feedback."""
import argparse
from collections import deque
import json
from pathlib import Path
import time
from urllib.request import urlopen

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, PointCloud2
from bucket_vision.node import stamp, cloud_points, choose_pair


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--count',type=int,default=10)
    ap.add_argument('--min-pitch',type=float,default=None,
                    help='save only stationary frames at or beyond this head pitch (rad)')
    ap.add_argument('--timeout',type=float,default=None,
                    help='capture deadline in seconds; defaults to max(30, count*3)')
    ap.add_argument('--head-url',default='http://192.168.0.163:18778/head')
    ap.add_argument('--allow-missing-head',action='store_true',
                    help='save synchronized raw data without head pose for training only')
    args=ap.parse_args()
    if args.count<1:ap.error('--count must be positive')
    args.out.mkdir(parents=True,exist_ok=False)
    rclpy.init(); node=Node('bucket_stereo_capture_readonly')
    images=[deque(maxlen=60),deque(maxlen=60)]; clouds=deque(maxlen=30)
    for side in range(2):
        node.create_subscription(CompressedImage,f'/manifold/ODIN2/device0/camera{side}/compressed',
            lambda m,s=side:images[s].append((stamp(m),time.monotonic(),bytes(m.data),None)),qos_profile_sensor_data)
    node.create_subscription(PointCloud2,'/manifold/ODIN2/device0/cloud/raw',
        lambda m:clouds.append((stamp(m),time.monotonic(),cloud_points(m),m.header.frame_id)),qos_profile_sensor_data)
    last=0.; next_save=0.; start=time.monotonic(); saved=0
    try:
        while time.monotonic()-start < (args.timeout or max(30,args.count*3)) and saved<args.count:
            rclpy.spin_once(node,timeout_sec=.03)
            now=time.monotonic()
            if now<next_save: continue
            left,cloud=choose_pair(list(images[0]),list(clouds),now,last)
            if left is None or cloud is None or not images[1]:continue
            right=min(images[1],key=lambda x:abs(x[0]-left[0]))
            if abs(left[0]-right[0])>.005 or now-right[1]>1.:continue
            requested=time.monotonic()
            try:
                with urlopen(args.head_url,timeout=.3) as response:head=json.load(response)
            except (OSError,ValueError):head=None
            rtt=time.monotonic()-requested
            valid_head=(head is not None and head.get('age_s') is not None
                        and head['age_s']+rtt<=.1 and len(head.get('q',[]))==2
                        and len(head.get('v',[]))==2
                        and np.isfinite(head['q']+head['v']).all()
                        and max(abs(v) for v in head['v'])<=.005)
            if args.min_pitch is not None:
                valid_head = valid_head and head['q'][0] >= args.min_pitch
            if not valid_head and (not args.allow_missing_head or args.min_pitch is not None):continue
            prefix=args.out/f'pair_{saved:03d}'
            prefix.with_suffix('.left.jpg').write_bytes(left[2])
            prefix.with_suffix('.right.jpg').write_bytes(right[2])
            np.savez_compressed(prefix.with_suffix('.npz'),points=cloud[2],
                                head_q=head['q'] if valid_head else [float('nan')]*2)
            metadata=dict(left_stamp=left[0],right_stamp=right[0],cloud_stamp=cloud[0],
                          stereo_skew_s=abs(left[0]-right[0]),cloud_skew_s=abs(left[0]-cloud[0]),
                          head=head if valid_head else None,head_request_rtt_s=rtt,
                          head_sync='stationary_receipt_time_only' if valid_head else 'unavailable',
                          train_only=not valid_head)
            prefix.with_suffix('.json').write_text(json.dumps(metadata,indent=2)+'\n')
            print(prefix.name,metadata['stereo_skew_s'],flush=True)
            saved+=1;last=left[0];next_save=time.monotonic()+1
    finally:
        node.destroy_node();rclpy.try_shutdown()
    if saved<args.count:raise SystemExit(f'Only captured {saved}/{args.count} synchronized pairs')


if __name__=='__main__':main()
