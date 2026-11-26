# Tutorial

Use the dashboard to estimate speed from a short, fixed-frame-rate dashcam clip at 20 fps or higher. See the [video requirements](REFERENCE.md#app-inputs-and-limits).

1. Open the [live demo](https://dashcam-speed-demo.vercel.app/) and select **Upload video**. The first frame appears in the preview.
2. Select **CNN** and click **Run**. Watch the speed chart fill as the frame and its optical flow update.
3. After the status changes to **Complete**, drag **Review time** to an earlier point. The cropped colour frame, flow and predicted speed update together.
4. Choose a second point on the slider. Compare the speed readouts and the flow images. Flow colour indicates motion direction and brightness indicates magnitude.
