# SAED Ring Pattern Analyser (MVP)

## Install and run
```
pip install -r requirements.txt
streamlit run app.py
```
Opens at http://localhost:8501.
Phone on same Wi-Fi: `streamlit run app.py --server.address 0.0.0.0`, then open `http://<computer-IP>:8501`.

## Workflow (tabs)
1. **Image**: upload; crop to ONE pattern (e.g. panel b only).
2. **Calibrate**: scale bar length in px and its value (e.g. 105 px = 5 1/nm).
3. **Centre**: enter the direct-beam x,y (cropped-image px), nudge with arrows, or press Auto-centre.
4. **Mask**: exclude the bright centre (inner radius), the beam stop (angular sector or polygon), and text/scale bar (rectangles).
5. **Profile**: ring detection; adjust prominence if rings are missed or noise is picked.
6. **Identify**: ring-ratio check (SC/BCC/FCC/diamond) and phase matching (cubic library, ZnO, CdS, TiO2, graphite, or CIF upload).
7. **Export**: CSV, annotated PNG, settings JSON.

## Tips for pattern b
- Crop to the right-hand panel; mark the "5 1/nm" bar, the camera icon, and the beam-stop wedge as masked.
- The beam stop points right from the centre: enable the sector mask, about -25 to 25 degrees.
- Measure the scale bar length in px on the cropped image, as the crop does not rescale it.
- Ring patterns are ambiguous: use the ranked results as guidance, and confirm with EDS/XRD.
