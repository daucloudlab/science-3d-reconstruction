from pathlib import Path
import argparse
import numpy as np
import nibabel as nib
import vtk

from vedo import Mesh, show, Text2D


LABEL_NAMES = {
    1: "femur",
    2: "tibia",
    3: "fibula",
    4: "patella",
}

LABEL_COLORS = {
    1: "red",
    2: "lime",
    3: "deepskyblue",
    4: "magenta",
}


def load_nifti_labelmap(path: str, num_classes: int = 5):
    """
    Загружает .nii/.nii.gz через nibabel.
    Если маска сохранена в float16/float32, но реально содержит классы 0..4,
    то округляем и приводим к int16.
    """
    nii = nib.load(path)
    data = nii.get_fdata(dtype=np.float32)  # читаем безопасно
    affine = nii.affine

    # Если это label map, но в float16 -> округляем
    labelmap = np.rint(data).astype(np.int16)
    labelmap = np.clip(labelmap, 0, num_classes - 1)

    return labelmap, affine, nii.header


def numpy_to_vtk_image(labelmap: np.ndarray, affine: np.ndarray) -> vtk.vtkImageData:
    """
    Переводит numpy volume -> vtkImageData с учетом spacing/origin.
    Предполагаем, что labelmap имеет форму (X, Y, Z).

    Важно:
    - VTK хранит данные как point scalars в порядке Fortran-like flatten.
    - Для STL самое важное — чтобы spacing был корректный.
    """
    labelmap = np.ascontiguousarray(labelmap)

    nx, ny, nz = labelmap.shape

    # spacing оцениваем из affine
    sx = float(np.linalg.norm(affine[:3, 0]))
    sy = float(np.linalg.norm(affine[:3, 1]))
    sz = float(np.linalg.norm(affine[:3, 2]))

    # origin берем из affine
    origin = tuple(map(float, affine[:3, 3]))

    image = vtk.vtkImageData()
    image.SetDimensions(nx, ny, nz)
    image.SetSpacing(sx, sy, sz)
    image.SetOrigin(origin)

    flat = labelmap.ravel(order="F")

    vtk_arr = vtk.vtkUnsignedShortArray()
    vtk_arr.SetNumberOfComponents(1)
    vtk_arr.SetNumberOfTuples(flat.size)
    vtk_arr.SetName("Labels")

    for i, v in enumerate(flat):
        vtk_arr.SetValue(i, int(v))

    image.GetPointData().SetScalars(vtk_arr)
    return image


def threshold_label(image: vtk.vtkImageData, label_value: int) -> vtk.vtkImageData:
    """
    Делает бинарный volume:
    нужный label -> 1
    остальное -> 0
    """
    thresh = vtk.vtkImageThreshold()
    thresh.SetInputData(image)
    thresh.ThresholdBetween(label_value, label_value)
    thresh.SetInValue(1)
    thresh.SetOutValue(0)
    thresh.SetOutputScalarTypeToUnsignedChar()
    thresh.Update()
    return thresh.GetOutput()


def extract_surface(binary_image: vtk.vtkImageData) -> vtk.vtkPolyData:
    """
    Извлечение поверхности из бинарного объема.
    Для сегментационных масок это хороший вариант.
    """
    if hasattr(vtk, "vtkDiscreteFlyingEdges3D"):
        algo = vtk.vtkDiscreteFlyingEdges3D()
    else:
        algo = vtk.vtkDiscreteMarchingCubes()

    algo.SetInputData(binary_image)
    algo.SetValue(0, 1)
    algo.Update()
    return algo.GetOutput()


def keep_largest_component(poly: vtk.vtkPolyData) -> vtk.vtkPolyData:
    """
    Оставляет только крупнейшую компоненту.
    """
    conn = vtk.vtkConnectivityFilter()
    conn.SetInputData(poly)
    conn.SetExtractionModeToLargestRegion()
    conn.Update()

    geom = vtk.vtkGeometryFilter()
    geom.SetInputData(conn.GetOutput())
    geom.Update()
    return geom.GetOutput()


def clean_polydata(poly: vtk.vtkPolyData) -> vtk.vtkPolyData:
    cleaner = vtk.vtkCleanPolyData()
    cleaner.SetInputData(poly)
    cleaner.Update()
    return cleaner.GetOutput()


def smooth_polydata(poly: vtk.vtkPolyData, iterations: int = 15, pass_band: float = 0.1) -> vtk.vtkPolyData:
    if iterations <= 0:
        return poly

    smoother = vtk.vtkWindowedSincPolyDataFilter()
    smoother.SetInputData(poly)
    smoother.SetNumberOfIterations(iterations)
    smoother.SetPassBand(pass_band)
    smoother.BoundarySmoothingOff()
    smoother.FeatureEdgeSmoothingOff()
    smoother.NonManifoldSmoothingOn()
    smoother.NormalizeCoordinatesOn()
    smoother.Update()
    return smoother.GetOutput()


def decimate_polydata(poly: vtk.vtkPolyData, reduction: float = 0.0) -> vtk.vtkPolyData:
    if reduction <= 0:
        return poly

    deci = vtk.vtkDecimatePro()
    deci.SetInputData(poly)
    deci.SetTargetReduction(reduction)
    deci.PreserveTopologyOn()
    deci.Update()
    return deci.GetOutput()


def compute_normals(poly: vtk.vtkPolyData) -> vtk.vtkPolyData:
    normals = vtk.vtkPolyDataNormals()
    normals.SetInputData(poly)
    normals.ConsistencyOn()
    normals.AutoOrientNormalsOn()
    normals.SplittingOff()
    normals.Update()
    return normals.GetOutput()


def write_stl(poly: vtk.vtkPolyData, out_path: str):
    writer = vtk.vtkSTLWriter()
    writer.SetFileName(out_path)
    writer.SetInputData(poly)
    writer.Write()


def append_polydata(poly_list: list[vtk.vtkPolyData]) -> vtk.vtkPolyData:
    app = vtk.vtkAppendPolyData()
    for poly in poly_list:
        app.AddInputData(poly)
    app.Update()

    cleaner = vtk.vtkCleanPolyData()
    cleaner.SetInputData(app.GetOutput())
    cleaner.Update()
    return cleaner.GetOutput()


def polydata_to_vedo_mesh(poly: vtk.vtkPolyData, color: str, alpha: float = 1.0) -> Mesh:
    m = Mesh(poly)
    m.c(color).alpha(alpha)
    return m


def build_mesh_for_label(
    vtk_image: vtk.vtkImageData,
    label_id: int,
    smooth_iterations: int = 15,
    pass_band: float = 0.1,
    decimate: float = 0.0,
    largest_only: bool = True,
):
    binary = threshold_label(vtk_image, label_id)
    poly = extract_surface(binary)

    if poly.GetNumberOfPoints() == 0:
        return None

    if largest_only:
        poly = keep_largest_component(poly)

    poly = clean_polydata(poly)
    poly = smooth_polydata(poly, iterations=smooth_iterations, pass_band=pass_band)
    poly = clean_polydata(poly)
    poly = decimate_polydata(poly, reduction=decimate)
    poly = compute_normals(poly)

    if poly.GetNumberOfPoints() == 0:
        return None

    return poly


def convert_and_visualize(
    input_nii: str,
    output_dir: str,
    labels=(1, 2, 3, 4),
    smooth_iterations: int = 15,
    pass_band: float = 0.1,
    decimate: float = 0.0,
    largest_only: bool = True,
    show_3d: bool = True,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Loading: {input_nii}")
    labelmap, affine, header = load_nifti_labelmap(input_nii)

    print(f"[INFO] Shape: {labelmap.shape}")
    print(f"[INFO] dtype after conversion: {labelmap.dtype}")
    print(f"[INFO] Unique labels: {np.unique(labelmap)}")

    vtk_image = numpy_to_vtk_image(labelmap, affine)

    vedo_meshes = []
    vtk_meshes = []

    for label_id in labels:
        name = LABEL_NAMES.get(label_id, f"class_{label_id}")
        color = LABEL_COLORS.get(label_id, "white")

        print(f"[INFO] Processing {label_id} ({name}) ...")
        poly = build_mesh_for_label(
            vtk_image=vtk_image,
            label_id=label_id,
            smooth_iterations=smooth_iterations,
            pass_band=pass_band,
            decimate=decimate,
            largest_only=largest_only,
        )

        if poly is None:
            print(f"[WARN] Label {label_id} is empty. Skipped.")
            continue

        out_file = output_dir / f"{name}.stl"
        write_stl(poly, str(out_file))
        print(f"[OK] Saved: {out_file}")

        vtk_meshes.append(poly)
        vedo_meshes.append(polydata_to_vedo_mesh(poly, color=color, alpha=1.0))

    if vtk_meshes:
        merged = append_polydata(vtk_meshes)
        merged = compute_normals(merged)

        merged_file = output_dir / "all_bones_merged.stl"
        write_stl(merged, str(merged_file))
        print(f"[OK] Saved: {merged_file}")

    if show_3d and vedo_meshes:
        txt = Text2D(
            "Knee bones 3D view\nred=femur, green=tibia, blue=fibula, magenta=patella",
            pos="top-left",
            s=0.9,
        )
        # show(*vedo_meshes, txt, axes=1, bg="white", viewup="z")
        show(*vedo_meshes, txt, axes=0, bg="white", viewup="z")
    elif show_3d:
        print("[WARN] No meshes to visualize.")


def main():
    parser = argparse.ArgumentParser(description="Convert knee mask NIfTI to STL and preview in vedo")
    parser.add_argument("--input", type=str, required=True, help="Path to .nii or .nii.gz mask")
    parser.add_argument("--outdir", type=str, required=True, help="Output folder")
    parser.add_argument("--labels", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--smooth-iters", type=int, default=15)
    parser.add_argument("--pass-band", type=float, default=0.1)
    parser.add_argument("--decimate", type=float, default=0.0)
    parser.add_argument("--no-largest", action="store_true")
    parser.add_argument("--no-show", action="store_true")

    args = parser.parse_args()

    convert_and_visualize(
        input_nii=args.input,
        output_dir=args.outdir,
        labels=args.labels,
        smooth_iterations=args.smooth_iters,
        pass_band=args.pass_band,
        decimate=args.decimate,
        largest_only=not args.no_largest,
        show_3d=not args.no_show,
    )


if __name__ == "__main__":
    main()