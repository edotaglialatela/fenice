# Unstructured meshes

The mesh reader accepts MSH 4.1 ASCII files containing linear triangles and convex quadrangles in a plane of constant z. Each exterior edge needs a line element on a curve with one named physical group. Include the fluid surfaces in physical groups when exporting so their cells are saved.

The reader maps sparse node tags to dense indices and orders cells along a Morton curve through their centroids. Each shared edge has one normal pointing out of its owner. The neighbouring cell uses the opposite sign. Each cell visits its edges in perimeter order.
