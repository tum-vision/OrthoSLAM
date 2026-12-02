<div align="center">

<p>
  <img src="media/orthoSLAM-animated.svg" width="160" alt="Drone flight and landmark height refinement">
</p>

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="media/orthoSLAM-wordmark-video-dark.webp">
    <img src="media/orthoSLAM-wordmark-video-light.webp" width="440" height="91" alt="OrthoSLAM">
  </picture>
</p>

<h1>Aerial Localization and Mapping without a Surface Model</h1>

</div>

This branch contains the [OrthoSLAM project website](https://tum-vision.github.io/OrthoSLAM/). The method walkthrough, results tables, 1080p video, and interactive explorer for all 36 flights run from the files in this checkout.

## Preview

From the repository root, start a static server.

```bash
python -m http.server 8765 --bind 127.0.0.1
```

Open [the local preview](http://127.0.0.1:8765/). For deployment, serve this branch's root with a static host.

- [catalog/](catalog/) contains the flight assets.
- [media/](media/) contains the project video and graphics.
- [vendor/](vendor/) contains the video player library and its license.

The [OrthoSLAM repository](https://github.com/tum-vision/OrthoSLAM) contains the code and reproduction instructions.
