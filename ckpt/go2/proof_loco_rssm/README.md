## Sim2Sim


```bash
unitree-sim-bridge --robot go2 --net lo --terrain parkour --sensor ckpt/go2/proof_loco_rssm/sim_depth_camera_sensor.yaml

unitree-controller --mode sim --net lo --ckpt ckpt/go2/proof_loco_rssm

unitree-visualizer --mode sim --robot go2 --net eth0 --camera --visualizer-yaml ckpt/go2/proof_loco_rssm/realsense.yaml
```


## Sim2Real


```bash
unitree-realsense --visualizer-yaml ckpt/go2/proof_loco_rssm/realsense.yaml

unitree-controller --mode real --net eth0 --ckpt ckpt/go2/proof_loco_rssm

unitree-visualizer --mode real --robot go2 --net eth0 --camera --visualizer-yaml ckpt/go2/proof_loco_rssm/realsense.yaml
```

