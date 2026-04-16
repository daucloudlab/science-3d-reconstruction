from vedo import Mesh, show

femur = Mesh("femur.stl").c("red")
tibia = Mesh("tibia.stl").c("lime")
fibula = Mesh("fibula.stl").c("deepskyblue")
patella = Mesh("patella.stl").c("magenta")

show(femur, tibia, fibula, patella, axes=1, bg="white", viewup="z")