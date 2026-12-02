# Map sources and licenses

The map files retain their source licenses. The [benchmark map downloads](https://github.com/tum-vision/OrthoSLAM/releases/tag/benchmark-maps-v1) contain the exact UAVScenes and MultiFly rasters used by the benchmark tools. Each archive includes its attribution and a SHA-256 manifest.

| Dataset | Map products and download |
| --- | --- |
| MovingDrone | Download the original orthophoto and surface model crops with the [MovingDrone downloader](https://github.com/cvg/orthotrack/blob/main/dataset/movingdrone.md). The upstream map preparation draws from [Berlin Geoportal](https://gdi.berlin.de/data/) and [GeoBasis-DE / LGB Brandenburg](https://data.geobasis-bb.de/geobasis/daten/). Berlin's [2025 DOP20RGBI](https://daten.berlin.de/datensaetze/digitale-farbige-orthophotos-2025-dop20rgbi-wms-6529de5a) and [surface model](https://daten.berlin.de/datensaetze/dom-digitales-oberflachenmodell-5f84f650) use [Data Licence Germany – Zero 2.0](https://www.govdata.de/dl-de/zero-2-0). The Brandenburg portal lists [Data Licence Germany – Attribution 2.0](https://www.govdata.de/dl-de/by-2-0) and credits GeoBasis-DE / LGB. See the original MovingDrone distribution for the year and product of each crop. |
| UAVScenes | The orthophotos and surface models were rasterized from the textured UAVScenes DJI Terra reconstructions. Credit Sijie Wang and colleagues, *UAVScenes: A Multi-Modal Dataset for UAVs* (ICCV 2025), and the underlying MARS-LVIG recordings. The [UAVScenes download and license](https://github.com/sijieaaa/UAVScenes#license) specifies academic use under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The derived UAVScenes map archive uses the same license. |
| MultiFly | The current orthophotos and surface models are cropped from the Bavarian [DOP20 RGB](https://geodaten.bayern.de/opengeodata/OpenDataDetail.html?pn=dop20rgb) and [DOM20](https://geodatenonline.bayern.de/opengeodata/OpenDataDetail.html?pn=dom20) GeoTIFFs. The 2016 and 2022 orthophotos come from the [historical DOP WMS](https://geodatenonline.bayern.de/geodatenonline/seiten/wms_dop_hist). These files use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [MultiFly dataset](https://github.com/markus-42/multifly) supplies the flight recordings separately. |

For the MultiFly map products, use the provider's attribution for modified
data. [Bayerische Vermessungsverwaltung attribution guidance](https://www.geodaten.bayern.de/odd/m/3/html/faq.html)

> Geobasisdaten: Bayerische Vermessungsverwaltung – www.geodaten.bayern.de (Daten verändert), Lizenz: CC BY 4.0
