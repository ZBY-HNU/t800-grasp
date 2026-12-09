"""Calibrated FishPoly stereo diagnostics. No command or pose publishers.

Stereo checks measure ray geometry and patch agreement, not semantic correctness
of the selected handle pixel or absolute hand-eye calibration accuracy.
"""
from pathlib import Path
import cv2
import numpy as np
import yaml
from .geometry import FishPoly, transform


class StereoRejected(ValueError):
    def __init__(self, reason, diagnostics):
        super().__init__(reason)
        self.diagnostics=diagnostics


class Stereo:
    def __init__(self, assets, size=(640,544)):
        config=yaml.safe_load((Path(assets)/'factory_camera.yaml').read_text())
        width,height=size
        self.size=size
        self.cameras=[FishPoly(config[f'cam_{s}_{width}_{height}']) for s in range(2)]
        self.transforms=[np.asarray(config[f'Tcl_{s}']).reshape(4,4) for s in range(2)]
        relative=self.transforms[1]@np.linalg.inv(self.transforms[0])
        scale=width/640
        self.K=np.array([[260.*scale,0,width/2],[0,260.*scale,height/2],[0,0,1.]])
        # OpenCV 5 rejects a flat 3-vector translation at stereoRectify (gemm
        # assertion); a (3,1) column vector is accepted by both 4.x and 5.x.
        R0,R1,P0,P1,_,_,_=cv2.stereoRectify(self.K,None,self.K,None,size,
                                          relative[:3,:3],relative[:3,3].reshape(3,1),
                                          flags=cv2.CALIB_ZERO_DISPARITY,alpha=0)
        self.rotations=[R0,R1];self.projections=[P0,P1]
        self.maps=[]
        y,x=np.mgrid[:height,:width];pix=np.column_stack((x.ravel(),y.ravel(),np.ones(x.size)))
        for camera,R,P in zip(self.cameras,self.rotations,self.projections):
            rays=pix@np.linalg.inv(P[:3,:3]).T@R
            uv=camera.project(rays).reshape(height,width,2).astype(np.float32)
            self.maps.append((uv[:,:,0],uv[:,:,1]))

    def rectify(self,left,right):
        if any(im.shape[:2] != self.size[::-1] for im in (left,right)):
            raise ValueError('STEREO_CALIBRATION_SIZE_MISMATCH')
        return [cv2.remap(im,*maps,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
                for im,maps in zip((left,right),self.maps)]

    def rectified_pixel(self,pixel,side=0):
        ray=self.cameras[side].rays([pixel])[0]
        rect=self.projections[side][:3,:3]@self.rotations[side]@ray
        return rect[:2]/rect[2]

    def raw_pixel(self,pixel,side=0):
        ray=self.rotations[side].T@np.linalg.inv(self.projections[side][:3,:3])@np.r_[pixel,1.]
        return self.cameras[side].project(ray)[0]

    def triangulate(self,left_uv,right_uv):
        rays=[camera.rays([uv])[0] for camera,uv in zip(self.cameras,(left_uv,right_uv))]
        poses=[np.linalg.inv(T) for T in self.transforms]
        origins=[T[:3,3] for T in poses]
        directions=[T[:3,:3]@r for T,r in zip(poses,rays)]
        A=np.column_stack((directions[0],-directions[1]))
        distance=np.linalg.lstsq(A,origins[1]-origins[0],rcond=None)[0]
        if np.any(distance<=0) or np.any(distance>4):raise ValueError('STEREO_INVALID_DEPTH')
        nearest=[o+d*s for o,d,s in zip(origins,directions,distance)]
        point=(nearest[0]+nearest[1])/2
        gap=float(np.linalg.norm(nearest[0]-nearest[1]))
        error=max(float(np.linalg.norm(c.project(transform(T,point))[0]-uv))
                  for c,T,uv in zip(self.cameras,self.transforms,(left_uv,right_uv)))
        if gap>.005 or error>1.:raise ValueError('STEREO_RAYS_DISAGREE')
        angle=float(np.arccos(np.clip(directions[0]@directions[1],-1,1)))
        if angle<.012:raise ValueError('STEREO_SMALL_TRIANGULATION_ANGLE')
        return dict(point=point,ray_gap_m=gap,reprojection_error_px=error,ray_angle_deg=float(np.rad2deg(angle)))

    @staticmethod
    def match_rectified(left,right,pixel,patch_radius=(8,8)):
        """Conservative epipolar patch match with ambiguity and reverse checks."""
        images=[cv2.cvtColor(im,cv2.COLOR_BGR2GRAY) if im.ndim==3 else im for im in (left,right)]
        x,y=np.round(pixel).astype(int); rx_patch,ry_patch=patch_radius; h,w=images[0].shape
        if min(patch_radius)<2:raise ValueError('STEREO_PATCH_TOO_SMALL')
        if not (100+rx_patch<=x<w-rx_patch-1 and ry_patch+3<=y<h-ry_patch-3):raise ValueError('STEREO_PATCH_OUTSIDE_VIEW')
        template=images[0][y-ry_patch:y+ry_patch+1,x-rx_patch:x+rx_patch+1]
        if template.std()<8:raise ValueError('STEREO_LOW_TEXTURE')
        # Positive disparity expected for the calibrated right camera.
        x0=x-100-rx_patch;x1=x-3+rx_patch+1;y0=y-ry_patch-2;y1=y+ry_patch+3
        score=cv2.matchTemplate(images[1][y0:y1,x0:x1],template,cv2.TM_CCOEFF_NORMED)
        _,peak,_,location=cv2.minMaxLoc(score); bx,by=location
        competitors=score.copy();competitors[:,max(0,bx-3):bx+4]=-1
        margin=float(peak-competitors.max())
        if peak<.80 or margin<.04:raise ValueError('STEREO_AMBIGUOUS_MATCH')
        dx=0.
        if 0<bx<score.shape[1]-1:
            a,b,c=score[by,bx-1:bx+2];den=float(a-2*b+c)
            if den< -1e-6:dx=float(np.clip(.5*(a-c)/den,-.5,.5))
        matched=np.array([x0+bx+rx_patch+dx,y0+by+ry_patch],float)
        # Reverse matching must recover the source pixel independently.
        rx,ry=np.round(matched).astype(int)
        patch=images[1][ry-ry_patch:ry+ry_patch+1,rx-rx_patch:rx+rx_patch+1]
        lo=max(rx_patch,rx+3);hi=min(w-rx_patch-1,rx+100)
        reverse=cv2.matchTemplate(images[0][ry-ry_patch-2:ry+ry_patch+3,lo-rx_patch:hi+rx_patch+1],patch,cv2.TM_CCOEFF_NORMED)
        _,reverse_peak,_,back=cv2.minMaxLoc(reverse)
        backpoint=np.array([lo+back[0],ry-2+back[1]])
        if reverse_peak<.8 or np.linalg.norm(backpoint-[x,y])>1.:raise ValueError('STEREO_REVERSE_MISMATCH')
        if abs(matched[1]-y)>1:raise ValueError('STEREO_EPIPOLAR_ERROR')
        # Preserve the fractional offset of the selected source keypoint.
        matched+=np.asarray(pixel)-[x,y]
        return dict(right_pixel=matched,correlation=float(peak),uniqueness_margin=margin,
                    reverse_error_px=float(np.linalg.norm(backpoint-[x,y])),disparity_px=float(pixel[0]-matched[0]))

    def match(self,left,right,pixel,patch_radius=(8,8)):
        pair=self.rectify(left,right)
        rect_pixel=self.rectified_pixel(pixel)
        match=self.match_rectified(*pair,rect_pixel,patch_radius=patch_radius)
        right_uv=self.raw_pixel(match.pop('right_pixel'),1)
        geometry=self.triangulate(pixel,right_uv)
        # Sensitivity to half a rectified pixel, not total measurement uncertainty.
        right_rect=self.rectified_pixel(right_uv,1)
        shifted=self.raw_pixel(right_rect+[.5,0],1)
        perturbed=self.triangulate(pixel,shifted)['point']
        sensitivity=float(np.linalg.norm(perturbed-geometry['point']))
        if sensitivity>.015:
            # Preserve quality evidence without exposing a rejected XYZ as a target.
            raise StereoRejected('STEREO_DEPTH_SENSITIVITY_TOO_HIGH',dict(
                **match,half_pixel_sensitivity_m=sensitivity,
                diagnostic_range_m=float(np.linalg.norm(geometry['point'])),
                ray_gap_m=geometry['ray_gap_m'],reprojection_error_px=geometry['reprojection_error_px']))
        return dict(**geometry,**match,right_uv=right_uv,half_pixel_sensitivity_m=sensitivity)

    def match_consensus(self,left,right,pixel):
        """Require three window sizes to agree on a *surface* diagnostic.

        Tuned on the taped handle capture at 1280x1088; this does not verify
        target semantics, hand-eye accuracy, or a cylinder's centre offset.
        """
        if self.size!=(1280,1088):raise ValueError('STEREO_CONSENSUS_REQUIRES_1280')
        matches=[self.match(left,right,pixel,patch_radius=(radius,8)) for radius in (18,22,26)]
        points=np.array([m['point'] for m in matches]);point=points.mean(axis=0)
        spread=float(np.max(np.linalg.norm(points[:,None]-points[None,:],axis=2)))
        if spread>.005:raise ValueError('STEREO_WINDOW_DISAGREEMENT')
        return dict(point=point,surface_point_only=True,metric_accuracy_verified=False,
                    window_spread_m=spread,half_pixel_sensitivity_m=max(m['half_pixel_sensitivity_m'] for m in matches),
                    correlation_min=min(m['correlation'] for m in matches),
                    reprojection_error_px=max(m['reprojection_error_px'] for m in matches),
                    right_uv=np.mean([m['right_uv'] for m in matches],axis=0))
