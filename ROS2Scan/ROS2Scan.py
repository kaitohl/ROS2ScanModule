import logging, os, sys, time, json
from pathlib import Path
from tokenize import String
from typing import Annotated, Optional

from numpy import disp
import vtk
from vtk.util.numpy_support import vtk_to_numpy, numpy_to_vtk
from vtk import VTK_POINTS
from std_msgs.msg import String

import slicer
from slicer.i18n import tr as _
from slicer.i18n import translate
from slicer.ScriptedLoadableModule import *
from slicer.util import VTKObservationMixin
from slicer.parameterNodeWrapper import (
    parameterNodeWrapper,
    WithinRange,
)
try:
    import open3d as o3d
except ImportError:
    slicer.util.pip_install('open3d')
    import open3d as o3d
    
try:
    import numpy as np
except ImportError:
    slicer.util.pip_install('numpy')
    import numpy as np
    
try:
    import lkh
except ImportError:
    slicer.util.pip_install('lkh')

try:
    from python_tsp.heuristics import solve_tsp_lin_kernighan
    from python_tsp.distances import tsplib_distance_matrix
except ImportError:
    slicer.util.pip_install('python-tsp')
    
    from python_tsp.heuristics import solve_tsp_lin_kernighan
    from python_tsp.distances import tsplib_distance_matrix
    
from slicer import vtkMRMLScalarVolumeNode

#
# ROS2Scan
#


class ROS2Scan(ScriptedLoadableModule):
    """Uses ScriptedLoadableModule base class, available at:
    https://github.com/Slicer/Slicer/blob/main/Base/Python/slicer/ScriptedLoadableModule.py
    """

    def __init__(self, parent):
        ScriptedLoadableModule.__init__(self, parent)
        self.parent.title = _("ROS2Scan")  # TODO: make this more human readable by adding spaces
        # TODO: set categories (folders where the module shows up in the module selector)
        self.parent.categories = [translate("qSlicerAbstractCoreModule", "Examples")]
        self.parent.dependencies = []  # TODO: add here list of module names that this module requires
        self.parent.contributors = ["John Doe (AnyWare Corp.)"]  # TODO: replace with "Firstname Lastname (Organization)"
        # TODO: update with short description of the module and a link to online module documentation
        # _() function marks text as translatable to other languages
        self.parent.helpText = _("""
This is an example of scripted loadable module bundled in an extension.
See more information in <a href="https://github.com/organization/projectname#ROS2Scan">module documentation</a>.
""")
        # TODO: replace with organization, grant and thanks
        self.parent.acknowledgementText = _("""
This file was originally developed by Jean-Christophe Fillion-Robin, Kitware Inc., Andras Lasso, PerkLab,
and Steve Pieper, Isomics, Inc. and was partially funded by NIH grant 3P41RR013218-12S1.
""")

        # Additional initialization step after application startup is complete
        slicer.app.connect("startupCompleted()", registerSampleData)


#
# Register sample data sets in Sample Data module
#


def registerSampleData():
    """Add data sets to Sample Data module."""
    # It is always recommended to provide sample data for users to make it easy to try the module,
    # but if no sample data is available then this method (and associated startupCompeted signal connection) can be removed.

    import SampleData

    iconsPath = os.path.join(os.path.dirname(__file__), "Resources/Icons")

    # To ensure that the source code repository remains small (can be downloaded and installed quickly)
    # it is recommended to store data sets that are larger than a few MB in a Github release.

    # ROS2Scan1
    SampleData.SampleDataLogic.registerCustomSampleDataSource(
        # Category and sample name displayed in Sample Data module
        category="ROS2Scan",
        sampleName="ROS2Scan1",
        # Thumbnail should have size of approximately 260x280 pixels and stored in Resources/Icons folder.
        # It can be created by Screen Capture module, "Capture all views" option enabled, "Number of images" set to "Single".
        thumbnailFileName=os.path.join(iconsPath, "ROS2Scan.png"),
        # Download URL and target file name
        uris="https://github.com/Slicer/SlicerTestingData/releases/download/SHA256/998cb522173839c78657f4bc0ea907cea09fd04e44601f17c82ea27927937b95",
        fileNames="ROS2Scan1.nrrd",
        # Checksum to ensure file integrity. Can be computed by this command:
        #  import hashlib; print(hashlib.sha256(open(filename, "rb").read()).hexdigest())
        checksums="SHA256:998cb522173839c78657f4bc0ea907cea09fd04e44601f17c82ea27927937b95",
        # This node name will be used when the data set is loaded
        nodeNames="ROS2Scan1",
    )

    # ROS2Scan2
    SampleData.SampleDataLogic.registerCustomSampleDataSource(
        # Category and sample name displayed in Sample Data module
        category="ROS2Scan",
        sampleName="ROS2Scan2",
        thumbnailFileName=os.path.join(iconsPath, "ROS2Scan.png"),
        # Download URL and target file name
        uris="https://github.com/Slicer/SlicerTestingData/releases/download/SHA256/1a64f3f422eb3d1c9b093d1a18da354b13bcf307907c66317e2463ee530b7a97",
        fileNames="ROS2Scan2.nrrd",
        checksums="SHA256:1a64f3f422eb3d1c9b093d1a18da354b13bcf307907c66317e2463ee530b7a97",
        # This node name will be used when the data set is loaded
        nodeNames="ROS2Scan2",
    )


#
# ROS2ScanParameterNode
#


@parameterNodeWrapper
class ROS2ScanParameterNode:
    """
    The parameters needed by module.

    inputVolume - The volume to threshold.
    imageThreshold - The value at which to threshold the input volume.
    invertThreshold - If true, will invert the threshold.
    thresholdedVolume - The output volume that will contain the thresholded volume.
    invertedVolume - The output volume that will contain the inverted thresholded volume.
    """

    inputVolume: vtkMRMLScalarVolumeNode
    imageThreshold: Annotated[float, WithinRange(-100, 500)] = 100
    invertThreshold: bool = False
    thresholdedVolume: vtkMRMLScalarVolumeNode
    invertedVolume: vtkMRMLScalarVolumeNode


#
# ROS2ScanWidget
#


class ROS2ScanWidget(ScriptedLoadableModuleWidget, VTKObservationMixin):
    """Uses ScriptedLoadableModuleWidget base class, available at:
    https://github.com/Slicer/Slicer/blob/main/Base/Python/slicer/ScriptedLoadableModule.py
    """

    def __init__(self, parent=None) -> None:
        """Called when the user opens the module the first time and the widget is initialized."""
        ScriptedLoadableModuleWidget.__init__(self, parent)
        VTKObservationMixin.__init__(self)  # needed for parameter node observation
        self.logic = None
        self._parameterNode = None
        self._parameterNodeGuiTag = None
        self.data = None

    def setup(self) -> None:
        """Called when the user opens the module the first time and the widget is initialized."""
        ScriptedLoadableModuleWidget.setup(self)

        # Load widget from .ui file (created by Qt Designer).
        # Additional widgets can be instantiated manually and added to self.layout.
        uiWidget = slicer.util.loadUI(self.resourcePath("UI/ROS2Scan.ui"))
        self.layout.addWidget(uiWidget)
        self.ui = slicer.util.childWidgetVariables(uiWidget)

        # Set scene in MRML widgets. Make sure that in Qt designer the top-level qMRMLWidget's
        # "mrmlSceneChanged(vtkMRMLScene*)" signal in is connected to each MRML widget's.
        # "setMRMLScene(vtkMRMLScene*)" slot.
        uiWidget.setMRMLScene(slicer.mrmlScene)

        # Create logic class. Logic implements all computations that should be possible to run
        # in batch mode, without a graphical user interface.
        self.logic = ROS2ScanLogic()

        # Connections

        # These connections ensure that we update parameter node when scene is closed
        self.addObserver(slicer.mrmlScene, slicer.mrmlScene.StartCloseEvent, self.onSceneStartClose)
        self.addObserver(slicer.mrmlScene, slicer.mrmlScene.EndCloseEvent, self.onSceneEndClose)

        # Buttons
        self.ui.connectButton.connect("clicked(bool)", self.onConnectButton)
        self.ui.pcButton.connect("clicked(bool)", self.onPointCloudButton)
        self.ui.roiButton.connect("clicked(bool)", self.onROICapture)
        self.ui.cropButton.connect("clicked(bool)", self.onCropButton)
        self.ui.tspButton.connect("clicked(bool)", self.ontspButton)
        self.ui.downsampleButton.connect("clicked(bool)", self.onDownsampleButton)
        self.ui.rostopicButton.connect("clicked(bool)", self.onROStopic)
        self.ui.executepushButton.connect("clicked(bool)", self.onexecutebutton)
        
        # Make sure parameter node is initialized (needed for module reload)
        self.initializeParameterNode()

    def cleanup(self) -> None:
        """Called when the application closes and the module widget is destroyed."""
        self.removeObservers()

    def enter(self) -> None:
        """Called each time the user opens this module."""
        # Make sure parameter node exists and observed
        self.initializeParameterNode()

    def exit(self) -> None:
        """Called each time the user opens a different module."""
        # Do not react to parameter node changes (GUI will be updated when the user enters into the module)
        if self._parameterNode:
            self._parameterNode.disconnectGui(self._parameterNodeGuiTag)
            self._parameterNodeGuiTag = None
            self.removeObserver(self._parameterNode, vtk.vtkCommand.ModifiedEvent, self._checkCanApply)

    def onSceneStartClose(self, caller, event) -> None:
        """Called just before the scene is closed."""
        # Parameter node will be reset, do not use it anymore
        self.setParameterNode(None)

    def onSceneEndClose(self, caller, event) -> None:
        """Called just after the scene is closed."""
        # If this module is shown while the scene is closed then recreate a new parameter node immediately
        if self.parent.isEntered:
            self.initializeParameterNode()

    def initializeParameterNode(self) -> None:
        """Ensure parameter node exists and observed."""
        # Parameter node stores all user choices in parameter values, node selections, etc.
        # so that when the scene is saved and reloaded, these settings are restored.

        self.setParameterNode(self.logic.getParameterNode())

        # Select default input nodes if nothing is selected yet to save a few clicks for the user
        if not self._parameterNode.inputVolume:
            firstVolumeNode = slicer.mrmlScene.GetFirstNodeByClass("vtkMRMLScalarVolumeNode")
            if firstVolumeNode:
                self._parameterNode.inputVolume = firstVolumeNode

    def setParameterNode(self, inputParameterNode: Optional[ROS2ScanParameterNode]) -> None:
        """
        Set and observe parameter node.
        Observation is needed because when the parameter node is changed then the GUI must be updated immediately.
        """

        if self._parameterNode:
            self._parameterNode.disconnectGui(self._parameterNodeGuiTag)
            self.removeObserver(self._parameterNode, vtk.vtkCommand.ModifiedEvent, self._checkCanApply)
        self._parameterNode = inputParameterNode
        if self._parameterNode:
            # Note: in the .ui file, a Qt dynamic property called "SlicerParameterName" is set on each
            # ui element that needs connection.
            self._parameterNodeGuiTag = self._parameterNode.connectGui(self.ui)
            self.addObserver(self._parameterNode, vtk.vtkCommand.ModifiedEvent, self._checkCanApply)
            self._checkCanApply()

    def _checkCanApply(self, caller=None, event=None) -> None:
        if self._parameterNode and self._parameterNode.inputVolume and self._parameterNode.thresholdedVolume:
            self.ui.applyButton.toolTip = _("Compute output volume")
            self.ui.applyButton.enabled = True
        else:
            self.ui.applyButton.toolTip = _("Select input and output volume nodes")
            self.ui.applyButton.enabled = False

    def onApplyButton(self) -> None:
        """Run processing when user clicks "Apply" button."""
        with slicer.util.tryWithErrorDisplay(_("Failed to compute results."), waitCursor=True):
            # Compute output
            self.logic.process(self.ui.inputSelector.currentNode(), self.ui.outputSelector.currentNode(),
                               self.ui.imageThresholdSliderWidget.value, self.ui.invertOutputCheckBox.checked)

            # Compute inverted output (if needed)
            if self.ui.invertedOutputSelector.currentNode():
                # If additional output volume is selected then result with inverted threshold is written there
                self.logic.process(self.ui.inputSelector.currentNode(), self.ui.invertedOutputSelector.currentNode(),
                                   self.ui.imageThresholdSliderWidget.value, not self.ui.invertOutputCheckBox.checked, showResult=False)

    def onConnectButton(self) -> None:
        TOPIC = self.ui.topicname.text
        try:
            rosLogic = slicer.util.getModuleLogic('ROS2')
            rosNode = rosLogic.GetDefaultROS2Node()
        except Exception as e:
            slicer.util.errorDisplay(f"ROS2 not available in this Slicer session.\n\n{e}",
                                    windowTitle="Slicer ↔ ROS2")
            return

        try:
            subPointCloud2 = self.logic.get_or_create_subscriber(rosNode, TOPIC, msg_type="PointCloud2")
        except Exception as e:
            slicer.util.errorDisplay(f"Failed to create/find subscriber for:\n{TOPIC}\n\n{e}",
                                    windowTitle="Slicer ↔ ROS2")
            return

        # Get last message
        pointCloudData = subPointCloud2.GetLastMessage()  
            
        if pointCloudData.GetNumberOfPoints() == 0:
            slicer.util.errorDisplay(f"No point cloud data received on topic:\n{TOPIC}",
                                    windowTitle="Slicer ↔ ROS2")
            return
        else:
            slicer.util.infoDisplay(f"Point cloud data received on topic:\n{TOPIC}\nNumber of points: {pointCloudData.GetNumberOfPoints()}",
                                    windowTitle="Slicer ↔ ROS2")
            self.data = pointCloudData
            
    def onPointCloudButton(self) -> None:
        self.logic.extract_and_display(self.data)
        
    def onROICapture(self) -> None:
        # Find the source model
        try:
            modelNode = slicer.util.getNode('PointCloud')
        except slicer.util.MRMLNodeNotFoundException:
            slicer.util.errorDisplay("No 'PointCloud' model found. Please create/load it first.",
                                    windowTitle="ROI")
            return

        # Create or reuse an ROI node
        try:
            roiNode = slicer.util.getNode('ROI')
        except slicer.util.MRMLNodeNotFoundException:
            roiNode = slicer.mrmlScene.AddNewNodeByClass('vtkMRMLMarkupsROINode', 'ROI')

        # ✅ Put ROI under the SAME parent transform as the model (same coordinate frame)
        roiNode.SetAndObserveTransformNodeID(modelNode.GetTransformNodeID())

        # Initialize ROI center/size from model's LOCAL bounding box
        pd = modelNode.GetPolyData()
        if not pd or pd.GetNumberOfPoints() == 0:
            slicer.util.errorDisplay("'PointCloud' has no points to bound an ROI.", windowTitle="ROI")
            return

        bounds = [0.0]*6
        pd.GetBounds(bounds)  # local coords: [xmin,xmax, ymin,ymax, zmin,zmax]
        xmin, xmax, ymin, ymax, zmin, zmax = bounds
        cx = 0.5*(xmin + xmax)
        cy = 0.5*(ymin + ymax)
        cz = 0.5*(zmin + zmax)

        # Reasonable default size: a fraction of the bounding box (e.g., 30%)
        sx = max(1e-3, (xmax - xmin) * 0.3)
        sy = max(1e-3, (ymax - ymin) * 0.3)
        sz = max(1e-3, (zmax - zmin) * 0.3)

        roiNode.SetCenter(cx, cy, cz)
        roiNode.SetRadiusXYZ(sx * 0.5, sy * 0.5, sz * 0.5)  # radius = half-size

        # Make it visible and easy to grab
        rdisp = roiNode.GetDisplayNode()
        if rdisp:
            rdisp.SetVisibility(True)

        
    def onCropButton(self) -> None:
        # --- Source model & ROI ---
        try:
            modelNode = slicer.util.getNode('PointCloud')
        except slicer.util.MRMLNodeNotFoundException:
            slicer.util.errorDisplay("No 'PointCloud' model found.", windowTitle="ROI crop")
            return
        try:
            roiNode = slicer.util.getNode('ROI')
        except slicer.util.MRMLNodeNotFoundException:
            slicer.util.errorDisplay("No 'ROI' node found. Click ROI first.", windowTitle="ROI crop")
            return

        # ✅ Ensure ROI lives in SAME coordinate frame as the model (model-local)
        roiNode.SetAndObserveTransformNodeID(modelNode.GetTransformNodeID())

        poly = modelNode.GetPolyData()
        if not poly or poly.GetNumberOfPoints() == 0:
            slicer.util.errorDisplay("'PointCloud' has no points.", windowTitle="ROI crop")
            return

        # --- Get model-local points and ROI bounds (also model-local now) ---
        pts = vtk_to_numpy(poly.GetPoints().GetData()).astype(float)

        xyz = [0.0, 0.0, 0.0]
        radius = [0.0, 0.0, 0.0]
        roiNode.GetCenter(xyz)
        roiNode.GetRadiusXYZ(radius)

        center = np.array(xyz, dtype=float)
        half   = np.array(radius, dtype=float)   # Markups ROI stores radius, not full size
        lo = center - half
        hi = center + half

        # --- Crop (axis-aligned box) ---
        mask = np.all((pts >= lo) & (pts <= hi), axis=1)
        kept = pts[mask]
        if kept.size == 0:
            slicer.util.errorDisplay("ROI crop kept 0 points. Adjust ROI position/size.", windowTitle="ROI crop")
            return

        # --- Build displayable point cloud (vertex cells) ---
        vtkPts = vtk.vtkPoints()
        vtkPts.SetData(numpy_to_vtk(kept, deep=True))
        outPoly = vtk.vtkPolyData()
        outPoly.SetPoints(vtkPts)

        verts = vtk.vtkVertexGlyphFilter()
        verts.SetInputData(outPoly)
        verts.Update()

        # --- Create/update output node and keep SAME parent transform as source ---
        name = 'PointCloud_ROI'
        try:
            croppedNode = slicer.util.getNode(name)
            newNode = False
        except slicer.util.MRMLNodeNotFoundException:
            croppedNode = slicer.mrmlScene.AddNewNodeByClass('vtkMRMLModelNode', name)
            newNode = True

        croppedNode.SetAndObservePolyData(verts.GetOutput())
        croppedNode.SetAndObserveTransformNodeID(modelNode.GetTransformNodeID())

        # Display as points with a visible size
        disp = croppedNode.GetDisplayNode()
        if not disp:
            disp = slicer.mrmlScene.AddNewNodeByClass('vtkMRMLModelDisplayNode')
            croppedNode.SetAndObserveDisplayNodeID(disp.GetID())
        # try:
        #     from vtk import VTK_POINTS
        #     disp.SetRepresentation(VTK_POINTS)
        # except Exception:
        #     pass
        # if hasattr(disp, "SetPointSize"):
        #     disp.SetPointSize(6)
        disp.SetVisibility(True)

        # (Optional) Hide ROI and/or source to reduce clutter
        roiNode.SetDisplayVisibility(False)
        modelNode.SetDisplayVisibility(False)

        slicer.util.infoDisplay(
            f"ROI crop complete.\nKept {kept.shape[0]} / {pts.shape[0]} points.",
            windowTitle="ROI crop"
        )


    def ontspButton(self) -> None:
        print("tsp button clicked")
        try:
            perm, length = self.logic.solve_tsp_on_cropped_node('PointCloud_ROI_Downsampled')
            slicer.util.infoDisplay(f"TSP solved, length={length:.3f}, points={len(perm)}", windowTitle="TSP")
        except Exception as e:
            slicer.util.errorDisplay(f"TSP failed: {e}", windowTitle="TSP")
        
    def onDownsampleButton(self) -> None:
    # 1) Source ROI
        try:
            srcNode = slicer.util.getNode('PointCloud_ROI')
        except slicer.util.MRMLNodeNotFoundException:
            slicer.util.errorDisplay("No 'PointCloud_ROI' node found. Please crop first.", windowTitle="Downsample")
            return

        poly = srcNode.GetPolyData()
        n = poly.GetNumberOfPoints()
        if n == 0:
            slicer.util.errorDisplay("PointCloud_ROI has no points.", windowTitle="Downsample")
            return

        # 2) Desired keep fraction from UI (0–100)
        keep_fraction = max(0.0, min(1.0, self.ui.downsamplespinBox.value / 100.0))
        if keep_fraction <= 0.0:
            slicer.util.errorDisplay("Downsample fraction is 0%. Increase it.", windowTitle="Downsample")
            return

        # 3) Open3D periodic sampling: keep ~1/K of points
        #    K = round(1 / keep_fraction). e.g., 0.25 -> K=4 (keep every 4th point)
        K = int(round(1.0 / keep_fraction))
        K = max(1, K)

        # Get NumPy points and build O3D cloud
        pts = vtk_to_numpy(poly.GetPoints().GetData()).astype(float)
        if pts.shape[0] < K:
            slicer.util.infoDisplay("Fewer points than sampling period; returning original.", windowTitle="Downsample ROI")
            kept_pts = pts
        else:
            # Use the safe Open3D import you set up at module top:
            #   import open3d.cpu.pybind as o3d
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(pts)

            down = pcd.uniform_down_sample(every_k_points=K)
            kept_pts = np.asarray(down.points)

        # 4) Convert back to VTK with vertex cells
        vtkPts = vtk.vtkPoints()
        vtkPts.SetData(numpy_to_vtk(kept_pts, deep=True))
        outPoly = vtk.vtkPolyData(); outPoly.SetPoints(vtkPts)
        glyph = vtk.vtkVertexGlyphFilter(); glyph.SetInputData(outPoly); glyph.Update()

        # 5) Create/update output node
        name = 'PointCloud_ROI_Downsampled'
        try:
            outNode = slicer.util.getNode(name)
        except slicer.util.MRMLNodeNotFoundException:
            outNode = slicer.mrmlScene.AddNewNodeByClass('vtkMRMLModelNode', name)

        outNode.SetAndObservePolyData(glyph.GetOutput())
        outNode.SetAndObserveTransformNodeID(srcNode.GetTransformNodeID())  # same pose

        # 6) Display as points with a visible size
        disp = outNode.GetDisplayNode()
        if not disp:
            disp = slicer.mrmlScene.AddNewNodeByClass('vtkMRMLModelDisplayNode')
            outNode.SetAndObserveDisplayNodeID(disp.GetID())
        disp.SetRepresentation(VTK_POINTS)  # 0=Points
        try:
            disp.SetPointSize(max(3, getattr(disp, "GetPointSize", lambda: 3)()))
        except Exception:
            pass
        disp.SetVisibility(True)
        srcNode.SetDisplayVisibility(False)

        kept = outNode.GetPolyData().GetNumberOfPoints()
        slicer.util.infoDisplay(
            f"Open3D uniform downsample (every {K} pts).\n"
            f"Original: {n} → Kept: {kept} ({kept/max(1,n):.1%})",
            windowTitle="Downsample ROI"
        )
        
    def onROStopic(self) -> None:
        # 1) Collect ordered world points (already in robot/world frame)
        try:
            pts_world = self.logic.collect_tsp_points_world()
            # Convert pts_world to meters
            pts_world = [(x/1000.0, y/1000.0, z/1000.0) for (x,y,z) in pts_world]
        except Exception as e:
            slicer.util.errorDisplay(f"No ordered points: {e}", windowTitle="Slicer ↔ ROS2")
            return
        if not pts_world:
            slicer.util.errorDisplay("Ordered path is empty.", windowTitle="Slicer ↔ ROS2")
            return

        # 2) ROS2 node
        try:
            rosLogic = slicer.util.getModuleLogic('ROS2')
            rosNode  = rosLogic.GetDefaultROS2Node()
        except Exception as e:
            slicer.util.errorDisplay(f"ROS2 not available.\n\n{e}", windowTitle="Slicer ↔ ROS2")
            return

        # 3) Get or create a DoubleArray publisher on /ordered_points
        topic = "/ordered_points"
        pub = None
        # Try to reuse an existing DoubleArray publisher for this topic
        it = slicer.mrmlScene.GetNodes().NewIterator(); it.InitTraversal()
        while not it.IsDoneWithTraversal():
            n = it.GetCurrentObject(); it.GoToNextItem()
            if n.GetClassName().startswith("vtkMRMLROS2PublisherDoubleArrayNode"):
                # topic name can usually be obtained via attribute or GetTopic()
                t = None
                if hasattr(n, "GetTopic"):
                    try: t = n.GetTopic()
                    except Exception: t = None
                if t is None:
                    # fallback to attributes some builds use
                    for key in ("ROS2PublisherTopic","ROS2Topic","Topic"):
                        if n.HasAttribute(key):
                            t = n.GetAttribute(key); break
                if t == topic:
                    pub = n
                    break

        if pub is None:
            pub = rosNode.CreateAndAddPublisherNode('vtkMRMLROS2PublisherDoubleArrayNode', topic)
            if pub is None:
                slicer.util.errorDisplay(f"Could not create DoubleArray publisher for {topic}", windowTitle="Slicer ↔ ROS2")
                return

        # 4) Build vtkDoubleArray: flattened [x0,y0,z0,x1,y1,z1,...]
        arr = np.asarray(pts_world, dtype=float).reshape(-1)  # shape -> (N*3,)
        vtk_arr = numpy_to_vtk(arr, deep=True)  # VTK_DOUBLE by default

        # 5) Publish
        try:
            pub.Publish(vtk_arr)
        except Exception as e:
            slicer.util.errorDisplay(f"Publish failed: {e}", windowTitle="Slicer ↔ ROS2")
            return

        slicer.util.infoDisplay(
            f"✓ Published {len(pts_world)} points to {topic} as Float64MultiArray (flat xyz triplets).",
            windowTitle="Slicer ↔ ROS2"
        )
        
    def onexecutebutton(self) -> None:
        try:
            rosLogic = slicer.util.getModuleLogic('ROS2')
            rosNode  = rosLogic.GetDefaultROS2Node()
        except Exception as e:
            slicer.util.errorDisplay(f"ROS2 not available.\n\n{e}", windowTitle="Slicer ↔ ROS2")
            return

        topic_name = '/execute_preplanned_trajectory'
        node_class = 'vtkMRMLROS2PublisherStringNode'

        # Check if a publisher for this topic already exists in the MRML scene
        existing_pub = None
        for node in slicer.mrmlScene.GetNodesByClass(node_class):
            if node.GetTopicName() == topic_name:
                existing_pub = node
                break

        # Use existing publisher if found; otherwise, create a new one
        if existing_pub:
            pub = existing_pub
        else:
            pub = rosNode.CreateAndAddPublisherNode(node_class, topic_name)
            if pub is None:
                slicer.util.errorDisplay(
                    f"Could not create String publisher for {topic_name}",
                    windowTitle="Slicer ↔ ROS2"
                )
                return

        # Publish trigger (empty or whitespace string)
        try:
            pub.Publish("")  # empty string as trigger
        except Exception as e:
            slicer.util.errorDisplay(f"Publish failed: {e}", windowTitle="Slicer ↔ ROS2")
            return

        slicer.util.infoDisplay(
            f"Sent execute trigger to {topic_name}.",
            windowTitle="Execute pre-planned trajectory"
        )

        
        
        
class ROS2ScanLogic(ScriptedLoadableModuleLogic):
    """This class should implement all the actual
    computation done by your module.  The interface
    should be such that other python code can import
    this class and make use of the functionality without
    requiring an instance of the Widget.
    Uses ScriptedLoadableModuleLogic base class, available at:
    https://github.com/Slicer/Slicer/blob/main/Base/Python/slicer/ScriptedLoadableModule.py
    """

    def __init__(self) -> None:
        """Called when the logic class is instantiated. Can be used for initializing member variables."""
        ScriptedLoadableModuleLogic.__init__(self)

    def getParameterNode(self):
        return ROS2ScanParameterNode(super().getParameterNode())

    def process(self,
                inputVolume: vtkMRMLScalarVolumeNode,
                outputVolume: vtkMRMLScalarVolumeNode,
                imageThreshold: float,
                invert: bool = False,
                showResult: bool = True) -> None:
        """
        Run the processing algorithm.
        Can be used without GUI widget.
        :param inputVolume: volume to be thresholded
        :param outputVolume: thresholding result
        :param imageThreshold: values above/below this threshold will be set to 0
        :param invert: if True then values above the threshold will be set to 0, otherwise values below are set to 0
        :param showResult: show output volume in slice viewers
        """

        if not inputVolume or not outputVolume:
            raise ValueError("Input or output volume is invalid")

        import time

        startTime = time.time()
        logging.info("Processing started")

        # Compute the thresholded output volume using the "Threshold Scalar Volume" CLI module
        cliParams = {
            "InputVolume": inputVolume.GetID(),
            "OutputVolume": outputVolume.GetID(),
            "ThresholdValue": imageThreshold,
            "ThresholdType": "Above" if invert else "Below",
        }
        cliNode = slicer.cli.run(slicer.modules.thresholdscalarvolume, None, cliParams, wait_for_completion=True, update_display=showResult)
        # We don't need the CLI module node anymore, remove it to not clutter the scene with it
        slicer.mrmlScene.RemoveNode(cliNode)

        stopTime = time.time()
        logging.info(f"Processing completed in {stopTime-startTime:.2f} seconds")
        
    def get_or_create_subscriber(self, rosNode, topic, msg_type='PointCloud2'):
        """
        Return an existing subscriber for `topic` if available, otherwise create one.
        - rosNode: the value returned by rosLogic.GetDefaultROS2Node()
        - topic: topic string, e.g. '/camera/camera/depth/color/points'
        - msg_type: message type name expected by CreateAndAddSubscriberNode (default 'PointCloud2')
        """
        # 1) Try rosNode-provided lookup methods (if present)
        # Try a few plausible method names without assuming any one exists.
        for lookup_name in ('GetSubscriberNodeByTopic', 'GetSubscriberByTopic', 'GetSubscriber', 'GetSubscriberNode'):
            lookup = getattr(rosNode, lookup_name, None)
            if callable(lookup):
                try:
                    sub = lookup(topic)
                    # If the API returns None for not-found, test and return only if found
                    if sub is not None:
                        return sub
                except Exception:
                    # ignore errors from unknown signatures; fallback to cache
                    pass

        # 2) Fallback: per-node Python-side cache (attach to rosNode so it persists)
        if not hasattr(rosNode, '_subscriber_cache'):
            rosNode._subscriber_cache = {}
        cache = rosNode._subscriber_cache
        if topic in cache:
            return cache[topic]

        # 3) Create and cache a new subscriber node
        sub = rosNode.CreateAndAddSubscriberNode(msg_type, topic)
        cache[topic] = sub
        return sub

    def extract_and_display(self, pointCloudData):
        """
        Extract and display the point cloud data.
        """
        # Create numpy array to hold point data
        numPoints = pointCloudData.GetNumberOfPoints()
        points_array = np.zeros((numPoints, 3))
        print("test")
        for i in range(numPoints):
            points_array[i] = pointCloudData.GetPoint(i)
        # Convert units from meters to millimeters (Realsense records in meters)

        points_array *= 1000.0
        
        print("test2")
        # Create Open3D point cloud
        pcd = o3d.geometry.PointCloud()  
        pcd.points = o3d.utility.Vector3dVector(points_array)  

        # Apply DBSCAN clustering  
        labels = np.array(pcd.cluster_dbscan(eps=20, min_points=10))  
        
        min_fraction = 0.01   # keep clusters with >= 1% of all points
        total_pts = len(labels)
        min_cluster_size = max(int(min_fraction * total_pts), 10)  # floor & safety

        positive_labels = labels[labels >= 0]
        if positive_labels.size == 0:
            kept_mask = np.zeros_like(labels, dtype=bool)
        else:
            counts = np.bincount(positive_labels)
            kept_cluster_ids = np.where(counts >= min_cluster_size)[0]
            kept_mask = np.isin(labels, kept_cluster_ids)

        filtered_points = points_array[kept_mask]
        
        # Convert back to vtkPoints  
        filteredVtkPoints = vtk.vtkPoints()  
        for point in filtered_points:  
            filteredVtkPoints.InsertNextPoint(point[0], point[1], point[2])  
        pointCloudDatanew = filteredVtkPoints

        # Create polydata  
        polydata = vtk.vtkPolyData()  
        polydata.SetPoints(pointCloudDatanew)  
        
        # Create vertices from scaled data  
        vertices = vtk.vtkVertexGlyphFilter()  
        vertices.SetInputData(polydata)  
        vertices.Update()  
        
        # Create model node  
        modelNode = slicer.mrmlScene.AddNewNodeByClass('vtkMRMLModelNode', 'PointCloud')  
        modelNode.SetAndObservePolyData(vertices.GetOutput())
        displayNode = slicer.mrmlScene.AddNewNodeByClass('vtkMRMLModelDisplayNode')  
        modelNode.SetAndObserveDisplayNodeID(displayNode.GetID())  
        displayNode.SetVisibility(True)  
    
    def create_tsp_with_lkh(self, filename, name, points):
        """Create TSP file using LKH library - WORKING VERSION"""
        problem = lkh.LKHProblem()
        problem.name = name
        problem.type = "TSP"
        problem.dimension = len(points)
        problem.edge_weight_type = "EUC_3D"
        # Use node_coords dict (1-based indices) as required by lkh
        node_coords = {}
        for i, (x, y, z) in enumerate(points, 1):
            node_coords[i] = (float(x), float(y), float(z))
        problem.node_coords = node_coords
        with open(filename, 'w') as f:
            f.write(problem.render())

    def solve_tsp_on_cropped_node(self, nodeName='PointCloud_ROI_Downsampled', max_points=3000):
        """
        Solve a TSP over the points of a model node using python-tsp (no TSPLIB files).
        Returns (perm, length). Creates/updates a 'TSP_Path' markups node with the ordered points.
        """

        # 1) Fetch points
        node = slicer.util.getNode(nodeName)
        if node is None:
            raise ValueError(f"Node '{nodeName}' not found in scene")
        pd = node.GetPolyData()
        if pd is None or pd.GetNumberOfPoints() == 0:
            raise ValueError(f"Node '{nodeName}' has no points")

        pts = vtk_to_numpy(pd.GetPoints().GetData()).astype(float)
        n = pts.shape[0]
        if n < 2:
            raise ValueError("Need at least two points for TSP")

        # Safety cap (optional): keep performance sane
        if n > max_points:
            logging.warning(f"[ROS2Scan] TSP capped to {n} points for performance.")

        # 2) Build 3D Euclidean distance matrix (NumPy, no SciPy required)
        # D[i, j] = ||pts[i] - pts[j]||_2
        diff = pts[:, None, :] - pts[None, :, :]
        D = np.sqrt((diff * diff).sum(axis=2)).astype(float)
        D = np.rint(D).astype(int)

        # 3) Solve TSP
        perm, length = solve_tsp_lin_kernighan(D)

        logging.info(f"TSP solved over {n} points, path length: {length:.3f}")

        # 4) Create/update markups node with ordered points
        # Remove previous one if exists
        try:
            existing = slicer.util.getNode('TSP_Path')
            if existing:
                slicer.mrmlScene.RemoveNode(existing)
        except Exception:
            pass

        markups = slicer.mrmlScene.AddNewNodeByClass('vtkMRMLMarkupsFiducialNode', 'TSP_Path')
        # keep same pose as source point cloud
        markups.SetAndObserveTransformNodeID(node.GetTransformNodeID())

        for i in perm:
            x, y, z = map(float, pts[int(i)])
            markups.AddControlPoint(vtk.vtkVector3d(x, y, z))
            
        # --- Hide fiducial labels (keep points visible) ---
        fdisp = markups.GetDisplayNode()
        if fdisp:
            fdisp.SetPointLabelsVisibility(False)
            fdisp.SetVisibility(False)
            # Optional cosmetics:
            # fdisp.SetGlyphScale(0.6)  # smaller control point glyphs

        # Create/update a model node that holds the line
        path_name = "TSP_PathLine"
        try:
            pathNode = slicer.util.getNode(path_name)
        except slicer.util.MRMLNodeNotFoundException:
            pathNode = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelNode", path_name)
            pathDisp = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelDisplayNode")
            pathNode.SetAndObserveDisplayNodeID(pathDisp.GetID())

        # Align the path with the same transform as the source cloud
        pathNode.SetAndObserveTransformNodeID(node.GetTransformNodeID())

        # Ordered coordinates
        pts_ordered = np.asarray([pts[int(i)] for i in perm], dtype=float)

        # VTK points
        vtkPts = vtk.vtkPoints()
        vtkPts.SetData(numpy_to_vtk(pts_ordered, deep=True))

        # One polyline cell that walks through all points in order
        polyLine = vtk.vtkPolyLine()
        polyLine.GetPointIds().SetNumberOfIds(len(pts_ordered))
        for j in range(len(pts_ordered)):
            polyLine.GetPointIds().SetId(j, j)

        cells = vtk.vtkCellArray()
        cells.InsertNextCell(polyLine)

        poly = vtk.vtkPolyData()
        poly.SetPoints(vtkPts)
        poly.SetLines(cells)

        pathNode.SetAndObservePolyData(poly)

        # Style the line so it’s clearly visible
        pathDisp = pathNode.GetDisplayNode()
        if pathDisp:
            pathDisp.SetVisibility(True)
            pathDisp.SetLineWidth(4)          # thicker line
            pathDisp.SetColor(0.2, 0.8, 0.2)  # optional color
            # 0=Points, 1=Wireframe, 2=Surface. Wireframe shows line cells best.
            pathDisp.SetRepresentation(1)

        return perm, float(length)
    
    def collect_tsp_points_world(self):
        """Get ordered WORLD coords from TSP_Path fiducials (after parent transform)."""
        try:
            fid = slicer.util.getNode('TSP_Path')  # vtkMRMLMarkupsFiducialNode
        except slicer.util.MRMLNodeNotFoundException:
            raise ValueError("TSP_Path fiducials not found")

        n = fid.GetNumberOfControlPoints()
        if n == 0:
            raise ValueError("TSP_Path has no control points")

        pts = []
        p = [0.0, 0.0, 0.0]
        for i in range(n):
            fid.GetNthControlPointPositionWorld(i, p)
            pts.append([float(p[0]), float(p[1]), float(p[2])])
        return pts
    
    # def find_publisher_by_topic(self, rosNode, topic: str):
    #     # Try common lookup methods if available
    #     for name in ("GetPublisherNodeByTopic", "GetPublisherByTopic",
    #                 "FindPublisherNodeByTopic", "FindPublisherByTopic"):
    #         fn = getattr(rosNode, name, None)
    #         if callable(fn):
    #             try:
    #                 node = fn(topic)
    #                 if node:
    #                     return node
    #             except Exception:
    #                 pass
    #     # Fallback: linear scan
    #     try:
    #         n = rosNode.GetNumberOfPublisherNodes()
    #         for i in range(n):
    #             pub = rosNode.GetNthPublisherNode(i)
    #             if hasattr(pub, "GetTopic") and pub.GetTopic() == topic:
    #                 return pub
    #     except Exception:
    #         pass
    #     return None

    # def get_or_create_doubletable_pub(self, rosNode, topic: str):
    #     pub = self.find_publisher_by_topic(rosNode, topic)
    #     if pub is not None:
    #         return pub
    #     # Create one if none found
    #     pub = rosNode.CreateAndAddPublisherNode("DoubleTable", topic)
    #     # Some builds return None if it already exists; re-scan once more
    #     if pub is None:
    #         pub = self.find_publisher_by_topic(rosNode, topic)
    #     return pub


       
#
# ROS2ScanTest
#


class ROS2ScanTest(ScriptedLoadableModuleTest):
    """
    This is the test case for your scripted module.
    Uses ScriptedLoadableModuleTest base class, available at:
    https://github.com/Slicer/Slicer/blob/main/Base/Python/slicer/ScriptedLoadableModule.py
    """

    def setUp(self):
        """Do whatever is needed to reset the state - typically a scene clear will be enough."""
        slicer.mrmlScene.Clear()

    def runTest(self):
        """Run as few or as many tests as needed here."""
        self.setUp()
        self.test_ROS2Scan1()

    def test_ROS2Scan1(self):
        """Ideally you should have several levels of tests.  At the lowest level
        tests should exercise the functionality of the logic with different inputs
        (both valid and invalid).  At higher levels your tests should emulate the
        way the user would interact with your code and confirm that it still works
        the way you intended.
        One of the most important features of the tests is that it should alert other
        developers when their changes will have an impact on the behavior of your
        module.  For example, if a developer removes a feature that you depend on,
        your test should break so they know that the feature is needed.
        """

        self.delayDisplay("Starting the test")

        # Get/create input data

        import SampleData

        registerSampleData()
        inputVolume = SampleData.downloadSample("ROS2Scan1")
        self.delayDisplay("Loaded test data set")

        inputScalarRange = inputVolume.GetImageData().GetScalarRange()
        self.assertEqual(inputScalarRange[0], 0)
        self.assertEqual(inputScalarRange[1], 695)

        outputVolume = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLScalarVolumeNode")
        threshold = 100

        # Test the module logic

        logic = ROS2ScanLogic()

        # Test algorithm with non-inverted threshold
        logic.process(inputVolume, outputVolume, threshold, True)
        outputScalarRange = outputVolume.GetImageData().GetScalarRange()
        self.assertEqual(outputScalarRange[0], inputScalarRange[0])
        self.assertEqual(outputScalarRange[1], threshold)

        # Test algorithm with inverted threshold
        logic.process(inputVolume, outputVolume, threshold, False)
        outputScalarRange = outputVolume.GetImageData().GetScalarRange()
        self.assertEqual(outputScalarRange[0], inputScalarRange[0])
        self.assertEqual(outputScalarRange[1], inputScalarRange[1])

        self.delayDisplay("Test passed")
