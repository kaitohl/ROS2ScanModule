import logging, os, sys, time, json
from pathlib import Path
from typing import Annotated, Optional

import vtk
from vtk.util.numpy_support import vtk_to_numpy, numpy_to_vtk
from vtk import VTK_POINTS

import slicer
import qt
from slicer.i18n import tr as _
from slicer.i18n import translate
from slicer.ScriptedLoadableModule import *
from slicer.util import VTKObservationMixin
from slicer.parameterNodeWrapper import (
    parameterNodeWrapper,
    WithinRange,
)
import numpy as np

from slicer import vtkMRMLScalarVolumeNode

# Optional imports for ROS2 kinematics (imported lazily where needed)
# from geometry_msgs.msg import Pose, Point, Quaternion
# from tf_transformations import quaternion_from_matrix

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
        self.robot = None
        self.planGroupName = ""
        self.tipLink = ""
        self.scanJointSolutions = []
        self.scanTrajectorySegments = []
        self.scanPreviewPoints = []
        self.scanPoses = []
        self.scanPreviewTimer = None
        self.scanPreviewIndex = 0
        self.scanPoseMarkers = []
        self.scanPoseMarkerVisuals = []

    def setup(self) -> None:
        """Called when the user opens the module the first time and the widget is initialized."""
        ScriptedLoadableModuleWidget.setup(self)

        # Load widget from .ui file (created by Qt Designer).
        # Additional widgets can be instantiated manually and added to self.layout.
        uiWidget = slicer.util.loadUI(self.resourcePath("UI/ROS2Scan.ui"))
        self.layout.addWidget(uiWidget)
        self.ui = slicer.util.childWidgetVariables(uiWidget)
        self.ui.topicname.setText("/camera/camera/depth/color/points")
        
        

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
        self.ui.rostopicButton.connect("toggled(bool)", self.onTogglePathVisualization)
        self.ui.trajectoryButton.connect("clicked(bool)", self.onTrajectoryButton)
        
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
        
        # Check if topic name is valid (non-empty)
        if not TOPIC or not TOPIC.strip():
            slicer.util.errorDisplay(
                "Please enter a ROS2 topic name before connecting.",
                windowTitle="Slicer ↔ ROS2"
            )
            return

        try:
            rosLogic = slicer.util.getModuleLogic('ROS2')
            rosNode = rosLogic.GetDefaultROS2Node()
        except Exception as e:
            slicer.util.errorDisplay(f"ROS2 not available in this Slicer session.\n\n{e}",
                                    windowTitle="Slicer ↔ ROS2")
            return

        try:
            subPointCloud2 = self.logic.get_or_create_subscriber(rosNode, TOPIC, msg_type="PolyData")
        except Exception as e:
            slicer.util.errorDisplay(f"Failed to create/find subscriber for:\n{TOPIC}\n\n{e}",
                                    windowTitle="Slicer ↔ ROS2")
            return

        # Wait for first message to arrive (with timeout)
        max_wait = 5.0  # 5 second timeout
        wait_interval = 0.2
        elapsed = 0.0
        
        print(f"[DEBUG] Waiting for messages on {TOPIC}...")
        
        while elapsed < max_wait:
            qt.QApplication.processEvents()
            pointCloudData = subPointCloud2.GetLastMessage()
            
            if pointCloudData is not None:
                num_points = pointCloudData.GetNumberOfPoints()
                if num_points > 0:
                    print(f"[DEBUG] ✓ Received {num_points} points on {TOPIC}")
                    break
                    
            time.sleep(wait_interval)
            elapsed += wait_interval
        else:
            # Timeout occurred
            pointCloudData = subPointCloud2.GetLastMessage()
            if pointCloudData is None:
                msg = f"No point cloud message received on topic:\n{TOPIC}\n\nWaited {max_wait:.1f}s with no response."
            else:
                num_pts = pointCloudData.GetNumberOfPoints()
                msg = f"Point cloud messages received but empty (0 points) on topic:\n{TOPIC}\n\nWaited {max_wait:.1f}s. Check topic/bridge configuration."
            slicer.util.errorDisplay(msg, windowTitle="Slicer ↔ ROS2")
            return
        
        # Success: we have data
        self.data = pointCloudData
        slicer.util.infoDisplay(f"Connected! Received {pointCloudData.GetNumberOfPoints()} points.\n\nClick 'Point Cloud' to display.",
                                windowTitle="Slicer ↔ ROS2")
            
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
    
        rosLogic = slicer.util.getModuleLogic("ROS2")
        rosNode = rosLogic.GetDefaultROS2Node()
        
        motionLogic = slicer.util.getModuleLogic("ROS2MotionControl")
        paramNode = motionLogic.getParameterNode()
        
        motionControlNode = slicer.mrmlScene.GetNodeByID(paramNode.motionControlNodeID)
        robotID = paramNode.robotNodeID
        robotNode = slicer.mrmlScene.GetNodeByID(robotID)
        
        
        rootTipLinks = None
        for _ in range(50):
            slicer.app.processEvents()
            rootTipLinks = robotNode.FindRootAndTipLinks()
            if rootTipLinks and len(rootTipLinks) >= 2:
                break
            time.sleep(0.2)

 

        rootLink, tipLink = rootTipLinks[:2]
        rootTransform = motionLogic.findRobotTransforms(rootLink, goal=True)

        MARKER_Z_OFFSET_MM = -400.0
        PATH_X_MM = 90.0
        PATH_Y_MM = 90.0
        PLANNING_TIME_SEC = 15.0
        

        # Build a Python list of built-in 3D pose markers
        # ---------------------------------------------------------------------------
        def wait_for_joint_state(joint_names, timeout_sec=5.0):
            deadline = time.time() + float(timeout_sec)
            while time.time() < deadline:
                slicer.app.processEvents()
                rosLogic.Spin()
                joint_values = motionLogic.GetCurrentJointState(joint_names)
                if joint_values and len(joint_values) == len(joint_names):
                    return list(joint_values)
                time.sleep(0.05)
            return []


        def create_marker_visuals(markers, radius_mm=6.0):
            if not markers:
                return None

            sphere = vtk.vtkSphereSource()
            sphere.SetRadius(float(radius_mm))
            sphere.SetThetaResolution(20)
            sphere.SetPhiResolution(20)
            sphere.Update()

            visualNodes = []
            for i, marker in enumerate(markers):
                visualNode = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelNode", f"{marker.GetName()}_Visual")
                visualNode.SetAndObservePolyData(sphere.GetOutput())

                displayNode = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelDisplayNode", f"{marker.GetName()}_Visual_Display")
                displayNode.SetColor(0.0, 0.8, 0.3)
                displayNode.SetOpacity(0.9)
                displayNode.SetVisibility3D(True)
                displayNode.SetVisibility2D(True)
                visualNode.SetAndObserveDisplayNodeID(displayNode.GetID())

                # Parent visual geometry to the marker transform so it follows marker edits.
                visualNode.SetAndObserveTransformNodeID(marker.GetID())
                visualNodes.append(visualNode)

            return visualNodes


        jointNames = list(robotNode.GetJoints())
        liveJointValues = wait_for_joint_state(jointNames)
        if not liveJointValues:
            raise RuntimeError(
                "Did not receive a valid /joint_states message within timeout. "
                "Verify the robot driver or state publisher is running, then retry."
            )

        startJointValues = []
        startJointNamesForPlanning = []
        startStateSource = "MoveIt current state (from live /joint_states)"
        markerAnchorJointValues = list(liveJointValues)
        markerAnchorSource = "current tip pose"

        anchorPoseRoot = vtk.vtkMatrix4x4()
        if robotNode.ComputeKDLFK(markerAnchorJointValues, anchorPoseRoot, tipLink) is None:
            raise RuntimeError("Failed to compute FK for marker anchor joint state.")

        rootWorld = vtk.vtkMatrix4x4()
        rootTransform.GetMatrixTransformToWorld(rootWorld)

        anchorPose = vtk.vtkMatrix4x4()
        vtk.vtkMatrix4x4.Multiply4x4(rootWorld, anchorPoseRoot, anchorPose)


        def pose_with_offset(sourceMatrix, dxMm, dyMm, dzMm):
            matrix = vtk.vtkMatrix4x4()
            matrix.DeepCopy(sourceMatrix)
            matrix.SetElement(0, 3, matrix.GetElement(0, 3) + dxMm)
            matrix.SetElement(1, 3, matrix.GetElement(1, 3) + dyMm)
            matrix.SetElement(2, 3, matrix.GetElement(2, 3) + dzMm)
            return matrix


        def pose_facing_down_with_offset(sourceMatrix, dxMm, dyMm, dzMm):
            """
            Like pose_with_offset, but the resulting pose always points straight down,
            regardless of the source matrix's orientation. Only the source's position
            is used as the base to offset from.
            """
            matrix = vtk.vtkMatrix4x4()
            matrix.Identity()

            # Same downward-orientation convention as makeScanTargetPose().
            matrix.SetElement(0, 0, -1.0)
            matrix.SetElement(1, 1,  1.0)
            matrix.SetElement(2, 2, -1.0)

            matrix.SetElement(0, 3, sourceMatrix.GetElement(0, 3) + dxMm)
            matrix.SetElement(1, 3, sourceMatrix.GetElement(1, 3) + dyMm)
            matrix.SetElement(2, 3, sourceMatrix.GetElement(2, 3) + dzMm)

            return matrix

        loweredAnchorPose = pose_with_offset(anchorPose, 0.0, 0.0, MARKER_Z_OFFSET_MM)
        poseMarkers = [
            motionLogic.CreatePoseMarker("PathPose_0", anchorPose),
            motionLogic.CreatePoseMarker("PathPose_1", pose_facing_down_with_offset(loweredAnchorPose, 0.0, 0.0, 0.0)),
            motionLogic.CreatePoseMarker("PathPose_2", pose_facing_down_with_offset(loweredAnchorPose, PATH_X_MM, 0.0, 0.0)),
            motionLogic.CreatePoseMarker("PathPose_3", pose_facing_down_with_offset(loweredAnchorPose, PATH_X_MM, PATH_Y_MM, 0.0)),
            motionLogic.CreatePoseMarker("PathPose_4", pose_facing_down_with_offset(loweredAnchorPose, 0.0, PATH_Y_MM, 0.0)),
        ]
        
        markerVisualNodes = create_marker_visuals(poseMarkers)

        print("Created pose markers:")
        for marker in poseMarkers:
            print("  ", marker.GetName())
        if markerVisualNodes:
            print(f"Created {len(markerVisualNodes)} marker visuals (spheres attached to transforms).")
        print(f"Start state source: {startStateSource}")
        print(f"Path starts at {markerAnchorSource}, then lowers before XY motion.")
        print(f"PathPose_1 is {abs(MARKER_Z_OFFSET_MM):.0f} mm below PathPose_0.")
        print(
            "Pose markers are visible; 3D editor widgets are hidden. "
            "Set marker.GetDisplayNode().SetEditorVisibility(True) to edit one interactively."
        )


        # ---------------------------------------------------------------------------
        # Plan a Cartesian trajectory through all marker poses
        # ---------------------------------------------------------------------------
        trajectory = motionLogic.PlanMoveItCartesianTrajectoryFromPoseMarkers(
            motionControlNode=motionControlNode,
            groupName=paramNode.planningGroup,
            poseMarkers=poseMarkers,
            relativeToNode=rootTransform,
            robotNode=robotNode,
            eefStepMeters=0.01,
            jumpThreshold=0.0,
            avoidCollisions=True,
            velocityScaling=0.5,
            accelerationScaling=0.5,
            planningTimeSec=PLANNING_TIME_SEC,
            startJointNames=startJointNamesForPlanning,
            startJointValues=startJointValues,
        )
        fraction = motionControlNode.GetLastCartesianPathFraction()
        if trajectory is None:
            print(f"MoveIt Cartesian path fraction: {fraction:.3f}")
            print("MoveIt did not return a usable Cartesian trajectory.")
            print("Try enabling one marker's editor widget and moving the marker closer to PathPose_0.")
        else:
            pointCount = len(trajectory.GetJointTrajectory().GetPoints())
            print(f"MoveIt Cartesian path fraction: {fraction:.3f}")
            print(f"Trajectory points: {pointCount}")
            if fraction < 0.99:
                print("Warning: MoveIt planned only a partial Cartesian path.")

            slicer.util.selectModule("ROS2MotionControl")
            motionWidget = slicer.util.getModuleWidget("ROS2MotionControl")

            if motionWidget.loadPlannedTrajectory(trajectory, enableExecute=True, lockPlanning=True):
                print("Trajectory loaded into the Motion Control GUI.")
                pathNode = motionWidget.addPlannedTrajectoryPolyline()
                if pathNode:
                    print(f"End-effector path displayed as: {pathNode.GetName()}")
                print("Plan controls are temporarily locked to avoid overwriting this external trajectory.")
                print("Use Preview, the scrubber, or Execute from the Motion Control module.")



        # print("tsp button clicked")
        # try:
        #     perm, length = self.logic.solve_tsp_on_cropped_node('PointCloud_ROI_Downsampled')
        #     slicer.util.infoDisplay(f"TSP solved, length={length:.3f}, points={len(perm)}", windowTitle="TSP")
        # except Exception as e:
        #     slicer.util.errorDisplay(f"TSP failed: {e}", windowTitle="TSP")
        #     return

        # # --- Build ordered world-coordinate scan points from TSP order ---
        # try:
        #     node = slicer.util.getNode('PointCloud_ROI_Downsampled')
        #     if node is None:
        #         raise RuntimeError("Downsampled point cloud node 'PointCloud_ROI_Downsampled' not found. Run Downsample first.")

        #     pd = node.GetPolyData()
        #     n = pd.GetNumberOfPoints()
        #     if n == 0:
        #         raise RuntimeError("Downsampled point cloud has no points")

        #     pts = vtk_to_numpy(pd.GetPoints().GetData()).astype(float)

        #     world_pts = []
        #     transformNodeID = node.GetTransformNodeID()
        #     mat = vtk.vtkMatrix4x4()
        #     if transformNodeID:
        #         tnode = slicer.mrmlScene.GetNodeByID(transformNodeID)
        #         if tnode:
        #             tnode.GetMatrixTransformToWorld(mat)
        #     else:
        #         mat.Identity()

        #     for idx in perm:
        #         p = pts[int(idx)]
        #         x, y, z = p[0], p[1], p[2]
        #         wx = mat.GetElement(0,0)*x + mat.GetElement(0,1)*y + mat.GetElement(0,2)*z + mat.GetElement(0,3)
        #         wy = mat.GetElement(1,0)*x + mat.GetElement(1,1)*y + mat.GetElement(1,2)*z + mat.GetElement(1,3)
        #         wz = mat.GetElement(2,0)*x + mat.GetElement(2,1)*y + mat.GetElement(2,2)*z + mat.GetElement(2,3)
        #         world_pts.append([float(wx), float(wy), float(wz)])

        #     self.scanPointsWorldMm = world_pts

        # except Exception as e:
        #     slicer.util.errorDisplay(f"Failed to compute ordered scan points: {e}", windowTitle="TSP Poses")
        #     return

        # # --- Build a pose marker directly at each scan point (no anchor waypoint needed) ---
        # STANDOFF_MM = 50.0  # distance to stand off the surface along tool Z

        # try:
        #     motionLogic = slicer.util.getModuleLogic("ROS2MotionControl")

        #     poseMarkers = self.logic.createScanPoseMarkers(
        #         motionLogic, world_pts, standoffMm=STANDOFF_MM
        #     )

        #     self.scanPoseMarkers = poseMarkers
        #     self.scanPoseMarkerVisuals = []  # no per-point visuals anymore

        #     print(f"Created {len(poseMarkers)} pose markers (hidden, pointing down):")
        #     for marker in poseMarkers:
        #         print("  ", marker.GetName())

        #     slicer.util.infoDisplay(
        #         f"Created {len(poseMarkers)} scan pose markers, pointing straight down "
        #         f"(standoff {STANDOFF_MM:.0f} mm).\n"
        #         f"Markers are hidden (no per-point widgets/visuals) for performance. "
        #         f"Run Trajectory to plan.",
        #         windowTitle="TSP Poses"
        #     )

        # except Exception as e:
        #     slicer.util.errorDisplay(f"Failed to build scan pose markers: {e}", windowTitle="TSP Poses")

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

        try:
            import open3d as o3d
        except ImportError as exc:
            slicer.util.errorDisplay(
                f"Open3D is not available in this Slicer session.\n\n{exc}",
                windowTitle="Downsample ROI"
            )
            return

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
        
    def onTogglePathVisualization(self) -> None:
        try:
            pathNode = slicer.util.getNode('TSP_PathLine')
            if pathNode is None:
                slicer.util.infoDisplay("No path visualization found. Run TSP first.", windowTitle="Toggle Path")
                return
            displayNode = pathNode.GetDisplayNode()
            if displayNode:
                checked = bool(self.ui.rostopicButton.checked)
                displayNode.SetVisibility(checked)
                status = "shown" if checked else "hidden"
                print(f"[ROS2Scan] Path visualization {status}.")
        except Exception as e:
            slicer.util.errorDisplay(f"Failed to toggle path visualization: {e}", windowTitle="Toggle Path")

    def onTrajectoryButton(self) -> None:
        # Plan a MoveIt Cartesian trajectory through the stored TSP poses.
        if not self.scanPoseMarkers:
            slicer.util.errorDisplay("No ordered scan poses available. Run TSP first.", windowTitle="Trajectory")
            return

        # Setup motion control parameters
        motionLogic = slicer.util.getModuleLogic("ROS2MotionControl")
        paramNode = motionLogic.getParameterNode()
        rosLogic = slicer.util.getModuleLogic("ROS2")
        motionControlNode = slicer.mrmlScene.GetNodeByID(paramNode.motionControlNodeID)
        
        if not motionControlNode:
            slicer.util.errorDisplay("Motion control parameter node not found. Open ROS2MotionControl and click Use first.", windowTitle="Trajectory")
            return
        
        robotID = paramNode.robotNodeID
        if not robotID:
            slicer.util.errorDisplay("No robot node found in motion control parameters. Open ROS2MotionControl and click Use first.", windowTitle="Trajectory")
            return
        
        robotNode = slicer.mrmlScene.GetNodeByID(robotID)
        rootTipLinks = None
        for _ in range(50):
            slicer.app.processEvents()
            rootTipLinks = robotNode.FindRootAndTipLinks()
            if rootTipLinks and len(rootTipLinks) >= 2:
                break
            time.sleep(0.2)

        if not rootTipLinks or len(rootTipLinks) < 2:
            raise RuntimeError(
                "Could not resolve robot root/tip links within timeout. "
                "Verify robot_state_publisher and TF are running."
            )

        rootLink, tipLink = rootTipLinks[:2]
        rootTransform = motionLogic.findRobotTransforms(rootLink, goal=True)           
        
        jointNames = list(robotNode.GetJoints())
        liveJointValues = wait_for_joint_state(jointNames)
        if not liveJointValues:
            raise RuntimeError(
                "Did not receive a valid /joint_states message within timeout. "
                "Verify the robot driver or state publisher is running, then retry."
            )

        startJointValues = []   
        startJointNamesForPlanning = []   
        
        rootWorld = vtk.vtkMatrix4x4()
        rootTransform.GetMatrixTransformToWorld(rootWorld)
        
        trajectory = motionLogic.PlanMoveItCartesianTrajectoryFromPoseMarkers(
            motionControlNode=motionControlNode,
            groupName=paramNode.planningGroup,
            poseMarkers=self.scanPoseMarkers,
            relativeToNode=rootTransform,
            robotNode=robotNode,
            eefStepMeters=0.01,
            jumpThreshold=0.0,
            avoidCollisions=True,
            velocityScaling=0.5,
            accelerationScaling=0.5,
            planningTimeSec=paramNode.planningTimeSec,
            startJointNames=startJointNamesForPlanning,
            startJointValues=startJointValues,
        )
        fraction = motionControlNode.GetLastCartesianPathFraction()
        if trajectory is None:
            print(f"MoveIt Cartesian path fraction: {fraction:.3f}")
            print("MoveIt did not return a usable Cartesian trajectory.")
            print("Try enabling one marker's editor widget and moving the marker closer to PathPose_0.")
        else:
            pointCount = len(trajectory.GetJointTrajectory().GetPoints())
            print(f"MoveIt Cartesian path fraction: {fraction:.3f}")
            print(f"Trajectory points: {pointCount}")
            if fraction < 0.99:
                print("Warning: MoveIt planned only a partial Cartesian path.")

            slicer.util.selectModule("ROS2MotionControl")
            motionWidget = slicer.util.getModuleWidget("ROS2MotionControl")

            if motionWidget.loadPlannedTrajectory(trajectory, enableExecute=True, lockPlanning=True):
                print("Trajectory loaded into the Motion Control GUI.")
                pathNode = motionWidget.addPlannedTrajectoryPolyline()
                if pathNode:
                    print(f"End-effector path displayed as: {pathNode.GetName()}")
                print("Plan controls are temporarily locked to avoid overwriting this external trajectory.")
                print("Use Preview, the scrubber, or Execute from the Motion Control module.")
    
    def wait_for_joint_state(joint_names, timeout_sec=5.0):
        deadline = time.time() + float(timeout_sec)
        while time.time() < deadline:
            slicer.app.processEvents()
            rosLogic.Spin()
            joint_values = motionLogic.GetCurrentJointState(joint_names)
            if joint_values and len(joint_values) == len(joint_names):
                return list(joint_values)
            time.sleep(0.05)
        return []   
        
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
        
    def get_or_create_subscriber(self, rosNode, topic, msg_type='PolyData'):
        """
        Return an existing subscriber for `topic` if available, otherwise create one.
        - rosNode: the value returned by rosLogic.GetDefaultROS2Node()
        - topic: topic string, e.g. '/camera/camera/depth/color/points'
        - msg_type: message type name expected by CreateAndAddSubscriberNode (default 'PolyData')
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
        try:
            import open3d as o3d
        except ImportError as exc:
            raise ImportError(f"open3d is not available in this Slicer session: {exc}") from exc

        progressDialog = qt.QProgressDialog("Extracting point cloud...", "Cancel", 0, 100, slicer.util.mainWindow())
        progressDialog.setWindowTitle("ROS2Scan")
        progressDialog.setWindowModality(qt.Qt.WindowModal)
        progressDialog.setMinimumDuration(0)
        progressDialog.setAutoClose(False)
        progressDialog.setAutoReset(False)
        progressDialog.setValue(0)
        qt.QApplication.processEvents()

        def update_progress(value, message=None):
            if message:
                progressDialog.setLabelText(message)
            progressDialog.setValue(value)
            qt.QApplication.processEvents()
            if progressDialog.wasCanceled:
                raise RuntimeError("Point cloud extraction was canceled")

        # Create numpy array to hold point data
        numPoints = pointCloudData.GetNumberOfPoints()
        update_progress(5, f"Preparing {numPoints} points...")
        points_array = np.zeros((numPoints, 3))
        print("test")
        for i in range(numPoints):
            points_array[i] = pointCloudData.GetPoint(i)
        update_progress(30, "Scaling point coordinates...")
        # Convert units from meters to millimeters (Realsense records in meters)

        points_array *= 1000.0
        
        print("test2")
        update_progress(45, "Building Open3D point cloud...")
        # Create Open3D point cloud
        pcd = o3d.geometry.PointCloud()  
        pcd.points = o3d.utility.Vector3dVector(points_array)  

        update_progress(60, "Clustering and filtering points...")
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
        
        update_progress(75, "Rebuilding VTK model data...")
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

        update_progress(90, "Centering the 3D view...")
        try:
            layoutManager = slicer.app.layoutManager()
            for index in range(layoutManager.threeDViewCount):
                threeDView = layoutManager.threeDWidget(index).threeDView()
                threeDView.resetFocalPoint()
                threeDView.resetCamera()
                threeDView.forceRender()
        except Exception:
            pass

        update_progress(100, "Extraction complete")
        progressDialog.close()
    
    def create_tsp_with_lkh(self, filename, name, points):
        """Create TSP file using LKH library - WORKING VERSION"""
        try:
            import lkh
        except ImportError as exc:
            raise ImportError(f"lkh is not available in this Slicer session: {exc}") from exc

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
        try:
            from python_tsp.heuristics import solve_tsp_lin_kernighan
        except ImportError as exc:
            raise ImportError(f"python-tsp is not available in this Slicer session: {exc}") from exc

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
    
    def createScanPoseMarkers(self, motionLogic, world_pts, standoffMm=50.0, namePrefix="ScanPose_"):
            """
            Create one CreatePoseMarker transform node per point, all sharing the
            same 'pointing straight down' orientation formula (makeScanTargetPose).
            Batched to avoid per-node scene/GUI overhead with large point counts.
            """
            poseMarkers = []

            # 1) Don't record each node individually on the undo stack.
            wasUndoEnabled = slicer.mrmlScene.GetUndoFlag()
            slicer.mrmlScene.SetUndoOff()

            # 2) Batch scene events so Slicer doesn't re-render/update the GUI per node.
            slicer.mrmlScene.StartState(slicer.mrmlScene.BatchProcessState)
            try:
                for i, wp in enumerate(world_pts):
                    targetPose = self.makeScanTargetPose(wp, standoffMm=standoffMm)
                    marker = motionLogic.CreatePoseMarker(f"{namePrefix}{i}", targetPose)
                    if marker is None:
                        raise RuntimeError(f"Failed to create pose marker {namePrefix}{i}")

                    # 3) Immediately hide the interactive widget - you don't need to
                    # see/edit 50 markers individually, this is what actually kills perf.
                    dispNode = marker.GetDisplayNode()
                    if dispNode:
                        dispNode.SetEditorVisibility(False)
                        dispNode.SetVisibility(False)

                    poseMarkers.append(marker)
            finally:
                slicer.mrmlScene.EndState(slicer.mrmlScene.BatchProcessState)
                if wasUndoEnabled:
                    slicer.mrmlScene.SetUndoOn()

            return poseMarkers


    def create_marker_visuals(markers, radius_mm=6.0):
        if not markers:
            return None

        sphere = vtk.vtkSphereSource()
        sphere.SetRadius(float(radius_mm))
        sphere.SetThetaResolution(20)
        sphere.SetPhiResolution(20)
        sphere.Update()

        visualNodes = []
        for i, marker in enumerate(markers):
            visualNode = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelNode", f"{marker.GetName()}_Visual")
            visualNode.SetAndObservePolyData(sphere.GetOutput())

            displayNode = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelDisplayNode", f"{marker.GetName()}_Visual_Display")
            displayNode.SetColor(0.0, 0.8, 0.3)
            displayNode.SetOpacity(0.9)
            displayNode.SetVisibility3D(True)
            displayNode.SetVisibility2D(True)
            visualNode.SetAndObserveDisplayNodeID(displayNode.GetID())

            # Parent visual geometry to the marker transform so it follows marker edits.
            visualNode.SetAndObserveTransformNodeID(marker.GetID())
            visualNodes.append(visualNode)

        return visualNodes      
    
    
    def pose_with_offset(sourceMatrix, dxMm, dyMm, dzMm):
        matrix = vtk.vtkMatrix4x4()
        matrix.DeepCopy(sourceMatrix)
        matrix.SetElement(0, 3, matrix.GetElement(0, 3) + dxMm)
        matrix.SetElement(1, 3, matrix.GetElement(1, 3) + dyMm)
        matrix.SetElement(2, 3, matrix.GetElement(2, 3) + dzMm)
        return matrix    
        
    
    def computeScanIKSolutions(
        self,
        robot,
        orderedPointsMm,
        tipLink,
        initialSeed,
        standoffMm=120.0,
        ikTimeout=0.05,
    ):
        """
        Compute IK for every ordered scan point.

        The first point uses initialSeed.
        Each next point uses the previous successful IK solution.
        """
        if robot is None:
            raise RuntimeError("Robot node is invalid.")

        if not orderedPointsMm:
            raise RuntimeError("No ordered scan points found. Run TSP first.")

        jointSolutions = []
        currentSeed = list(initialSeed) if initialSeed else []

        for i, pointMm in enumerate(orderedPointsMm):
            targetPose = self.makeScanTargetPose(
                pointMm=pointMm,
                standoffMm=standoffMm,
            )

            resultStr = robot.FindIKmoveit(
                targetPose,
                tipLink,
                currentSeed,
                ikTimeout,
            )

            solution = self.parseIKResult(resultStr)

            if solution is None:
                raise RuntimeError(
                    f"IK failed at scan point {i + 1}/{len(orderedPointsMm)}.\n\n"
                    f"Point: [{pointMm[0]:.2f}, {pointMm[1]:.2f}, {pointMm[2]:.2f}] mm"
                )

            jointSolutions.append(solution)
            currentSeed = solution

        print(f"[ROS2Scan] IK succeeded for {len(jointSolutions)} points.")
        return jointSolutions
    
    
    def makeScanTargetPose(self, pointMm, standoffMm=120.0):
        """
        Create target pose for one scan point.

        pointMm is in Slicer/world mm.
        standoffMm=120 matches the old C++ behavior of point[2] + 0.12 m.
        """
        x, y, z = pointMm

        targetPose = vtk.vtkMatrix4x4()
        targetPose.Identity()

        # 180 degrees about Y-axis.
        # Equivalent quaternion: x=0, y=1, z=0, w=0.
        targetPose.SetElement(0, 0, -1.0)
        targetPose.SetElement(1, 1,  1.0)
        targetPose.SetElement(2, 2, -1.0)

        targetPose.SetElement(0, 3, float(x))
        targetPose.SetElement(1, 3, float(y))
        targetPose.SetElement(2, 3, float(z) + float(standoffMm))

        return targetPose

    def parseIKResult(self, resultStr):
        """
        Parse comma-separated joint values returned by robot.FindIKmoveit().
        """
        if not resultStr or not str(resultStr).strip():
            return None

        try:
            values = [float(x) for x in str(resultStr).split(",")]
        except ValueError:
            return None

        return values if values else None



    def planScanTrajectorySegments(
        self,
        robot,
        groupName,
        jointSolutions,
        startJointValues,
        velocityScaling=0.2,
        accelerationScaling=0.2,
        planningTimeSec=2.0,
    ):
        """
        Plan point-to-point MoveIt trajectories.

        Segment 0: startJointValues -> jointSolutions[0]
        Segment 1: jointSolutions[0] -> jointSolutions[1]
        Segment 2: jointSolutions[1] -> jointSolutions[2]
        ...
        """
        if robot is None:
            raise RuntimeError("Robot node is invalid.")

        if not groupName:
            raise RuntimeError("MoveIt planning group is empty.")

        if not jointSolutions:
            raise RuntimeError("No IK solutions available for trajectory planning.")

        if not startJointValues:
            raise RuntimeError("No start joint values available.")

        if not hasattr(robot, "PlanMoveItTrajectoryFromStartJSON"):
            raise RuntimeError(
                "Missing C++ method:\n\n"
                "robot.PlanMoveItTrajectoryFromStartJSON(...)\n\n"
                "This is required so each segment can start from the previous IK solution."
            )

        trajectorySegments = []
        currentStart = list(startJointValues)

        for i, goalJoints in enumerate(jointSolutions):
            resultJson = robot.PlanMoveItTrajectoryFromStartJSON(
                groupName,
                currentStart,
                goalJoints,
                velocityScaling,
                accelerationScaling,
                planningTimeSec,
            )

            if not resultJson or str(resultJson).strip() == "{}":
                raise RuntimeError(
                    f"MoveIt planning failed at segment {i + 1}/{len(jointSolutions)}."
                )

            try:
                segment = json.loads(resultJson)
            except Exception as e:
                raise RuntimeError(
                    f"Could not parse trajectory JSON at segment {i + 1}:\n\n{e}"
                )

            if "points" not in segment or len(segment["points"]) == 0:
                raise RuntimeError(
                    f"MoveIt returned an empty trajectory at segment {i + 1}."
                )

            trajectorySegments.append(segment)
            currentStart = list(goalJoints)

        print(f"[ROS2Scan] Planning succeeded for {len(trajectorySegments)} segments.")
        return trajectorySegments

       
    def flattenTrajectorySegments(self, trajectorySegments):
        """
        Convert multiple planned trajectory segments into one preview list.
        """
        previewPoints = []

        for segIndex, segment in enumerate(trajectorySegments):
            points = segment.get("points", [])

            for pointIndex, trajPoint in enumerate(points):
                # Avoid duplicate boundary points between segments.
                if segIndex > 0 and pointIndex == 0:
                    continue

                previewPoints.append(trajPoint)

        return previewPoints
    
    def updateGoalRobotFromJoints(self, robot, jointValues):
        """
        Update goal robot transforms using FK.
        Same concept as ROS2MotionControlLogic.updategoalTransformsFromJointsKDL().
        """
        if not robot or not jointValues:
            return False

        try:
            segments = robot.GetSegments()
        except Exception as e:
            print(f"[ROS2Scan] Could not get robot segments: {e}")
            return False

        for linkName in segments:
            try:
                fkMatrix = vtk.vtkMatrix4x4()
                result = robot.ComputeLocalTransform(jointValues, fkMatrix, linkName)

                if result is None:
                    continue

                goalTransform = self.findGoalTransformForLink(linkName)
                if goalTransform:
                    goalTransform.SetMatrixTransformToParent(fkMatrix)

            except Exception as e:
                print(f"[ROS2Scan] Could not update goal transform for {linkName}: {e}")

        return True    
    

    def findGoalTransformForLink(self, linkName):
        """
        Find the goal transform created by CreateGoalStateRobot().
        """
        scene = slicer.mrmlScene
        prefix = f"{linkName}_model_"
        candidates = []

        for i in range(scene.GetNumberOfNodesByClass("vtkMRMLModelNode")):
            model = scene.GetNthNodeByClass(i, "vtkMRMLModelNode")
            if not model:
                continue

            modelName = model.GetName() or ""

            if modelName.startswith(prefix) and modelName.endswith("_goal"):
                indexText = modelName[len(prefix):-5]
                if indexText.isdigit():
                    candidates.append((int(indexText), model))

        if candidates:
            candidates.sort(key=lambda x: x[0])
            parent = candidates[0][1].GetParentTransformNode()
            if parent:
                return parent

        try:
            return slicer.util.getNode(f"{linkName}_goal_transform")
        except Exception:
            return None
        
    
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
