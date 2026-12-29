# Import garments into the Windows mirror

Start showroom/Start-Student.cmd and open http://127.0.0.1:8817/owner on the laptop. The standard launcher uses port 8787. Scan the QR code again after a server restart.

## One photo

Use File or paste for local photos and private cloud images. Press Ctrl + V after copying an image. Image link accepts public HTTPS image addresses, including a direct link copied from a shop photo. Product pages, sign-in links and sites that block downloads may fail. Save the photo and use File or paste instead. Use images you have permission to use.

Select the garment type and whether it is worn or photographed alone. Publish and choose HD photo on the phone. The mirror takes a still after three seconds. Large empty white margins on product shots are trimmed automatically. For tricky white-on-white items, check the published thumbnail.

## A dataset from another project

Upload a ZIP of up to 20 garment pictures under the 12 MB request limit. Include a UTF-8 CSV if the archive contains other photos or different categories. Use forward slashes and exact filenames. Without a CSV all JPEG, PNG and WebP files are treated as garments. Leave out people, pose maps and masks unless the CSV explicitly selects just the product files.

| Field | Accepted examples |
|---|---|
| image | image, photo, file, filename, image_path, garment_image, cloth, cloth_path, garment_path |
| name | name, title, product_name, garment_name |
| category | category, type, garment_type |
| source | source, style, photo_style |

Use tops, bottoms or one-pieces and flat-lay or model. Missing categories and styles use the form defaults. See training-data/garment-example.zip and showroom/static/garments.csv. The example ZIP has already been imported. Importing it again creates duplicate entries.

## A trained network for live video

Only use trusted local generator checkpoints compatible with the RTV recurrent 432 × 576 generator. The model must expect the same six channels, RGB vertex map followed by SSDP, the same normalization, body coordinates and recurrent state, and RGBA output. The tool checks keys and shapes. It cannot establish semantic compatibility from names. A generic diffusion model, dataset or hosted API cannot be installed as an RTV checkpoint.

Run in PowerShell at the project root. Substitute your actual paths.

```powershell
.rtv\Scripts\python tools/import_rtv.py "C:\Garments\latest_net_G.pth"
```

The checker recognizes state_dict, generator, netG and model containers and common prefixes. For renamed parameters add --rename "C:\Garments\names.json" to both commands. Use a JSON object with exact source tensor names as keys and local names as values. Only map weights that have the same meaning. Never bypass incompatible shapes.

After confirming the model structure and usage rights, build and publish on this machine. The command publishes after TensorRT parity validation and prints a preview path for inspection.

```powershell
.rtv\Scripts\python tools/import_rtv.py "C:\Garments\latest_net_G.pth" --publish --name "Blue shirt" --photo "C:\Garments\blue.jpg" --sleeve long
```

For a new garment with no compatible model, use Garment Studio and a matching worn video for live motion. A product picture alone uses FASHN still try-on. Higgsfield Outfit Swap results can be used as worn references when permitted. No Higgsfield account, weights or cloud service are connected.

