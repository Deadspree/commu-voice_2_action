using System.Collections.Generic;
using UnityEngine;

// Screen-space markers stay visible even when a reference lies inside the mesh.
[DefaultExecutionOrder(700)]
public class AceKeypointOverlay : MonoBehaviour
{
    public AceComparisonViews views;
    public bool showKeypoints=true,showLabels=true;
    public int markerDiameter=18;
    public int LastDrawnKeypoints {get;private set;}
    Texture2D disk;GUIStyle textStyle;
    static readonly Color[] colors={new Color(.9f,.17f,.29f),new Color(1f,.78f,.05f),new Color(.66f,.35f,.95f),new Color(0,.85f,.9f),new Color(1,.47f,.12f)};
    static readonly string[] humanNames={"Pelvis [0] · ROOT","Spine3 [9]","Head [15]","L wrist [20]","R wrist [21]"};
    static readonly string[] robotNames={"Base · ROOT","Torso","Head reference","L arm tip","R arm tip"};
    static readonly int[] jointIds={0,9,15,20,21};
    public bool TryGetPoint(int subject,int point,out Vector3 world)
    {
        world=Vector3.zero;if(!views||!views.comparison||subject<0||subject>2||point<0||point>4)return false;
        var p=views.comparison;
        if(subject==0)return p.TryGetHumanJointPosition(jointIds[point],out world);
        var rig=subject==1?p.bestRig:p.lastRig;if(!rig)return false;
        var markers=rig.Markers;int index=point<3?point:point==3?3:4;
        if(!markers[index])return false;world=markers[index].position;return true;
    }
    void Prepare()
    {
        if(textStyle==null){textStyle=new GUIStyle(GUI.skin.label){fontSize=12,fontStyle=FontStyle.Bold,alignment=TextAnchor.MiddleCenter};textStyle.normal.textColor=Color.white;}
        if(disk)return;disk=new Texture2D(64,64,TextureFormat.RGBA32,false);disk.hideFlags=HideFlags.HideAndDontSave;
        for(int y=0;y<64;y++)for(int x=0;x<64;x++){float radius=Vector2.Distance(new Vector2(x+.5f,y+.5f),new Vector2(32,32));disk.SetPixel(x,y,new Color(1,1,1,Mathf.Clamp01(32-radius)));}
        disk.Apply();
    }
    void Fill(Rect r,Color color){var old=GUI.color;GUI.color=color;GUI.DrawTexture(r,Texture2D.whiteTexture);GUI.color=old;}
    void Dot(Vector2 p,float diameter,Color color)
    {
        var old=GUI.color;GUI.color=new Color(.04f,.06f,.09f);GUI.DrawTexture(new Rect(p.x-diameter/2-3,p.y-diameter/2-3,diameter+6,diameter+6),disk);
        GUI.color=Color.white;GUI.DrawTexture(new Rect(p.x-diameter/2-1,p.y-diameter/2-1,diameter+2,diameter+2),disk);
        GUI.color=color;GUI.DrawTexture(new Rect(p.x-diameter/2,p.y-diameter/2,diameter,diameter),disk);GUI.color=old;
    }
    void Line(Vector2 from,Vector2 to,Color color)
    {
        var old=GUI.matrix;GUIUtility.RotateAroundPivot(Mathf.Atan2(to.y-from.y,to.x-from.x)*Mathf.Rad2Deg,from);Fill(new Rect(from.x,from.y,Vector2.Distance(from,to),2),color);GUI.matrix=old;
    }
    void OnGUI()
    {
        LastDrawnKeypoints=0;if(!views)views=GetComponent<AceComparisonViews>();if(!views||views.Cameras==null||views.comparison.Suite==null)return;Prepare();
        float y=views.headerPixels-24;Fill(new Rect(0,y-1,Screen.width,24),new Color(.08f,.1f,.14f));
        showKeypoints=GUI.Toggle(new Rect(8,y,104,22),showKeypoints,"Keypoints");showLabels=GUI.Toggle(new Rect(116,y,80,22),showLabels,"Labels");
        string[] legend={"Root","Torso","Head","Left","Right"};
        for(int i=0;i<5;i++){Dot(new Vector2(211+i*78,y+11),9,colors[i]);GUI.Label(new Rect(221+i*78,y,59,22),legend[i],textStyle);}
        if(!showKeypoints)return;
        for(int camIndex=0;camIndex<6;camIndex++)
        {
            var cam=views.Cameras[camIndex];if(!cam)continue;var pixel=cam.pixelRect;
            var panel=new Rect(pixel.x+5,Screen.height-pixel.yMax+29,pixel.width-10,pixel.height-34);
            var points=new Vector2[5];var valid=new bool[5];
            for(int k=0;k<5;k++)if(TryGetPoint(camIndex%3,k,out var world))
            {
                var p=cam.WorldToScreenPoint(world);points[k]=new Vector2(p.x,Screen.height-p.y);valid[k]=p.z>0&&panel.Contains(points[k]);
            }
            bool overlap=valid[3]&&valid[4]&&Vector2.Distance(points[3],points[4])<markerDiameter;
            var occupied=new List<Rect>();
            for(int k=0;k<5;k++)
            {
                if(!valid[k])continue;LastDrawnKeypoints++;
                float diameter=overlap&&k==3?markerDiameter+8:overlap&&k==4?markerDiameter*.58f:markerDiameter;Dot(points[k],diameter,colors[k]);
                if(!showLabels)continue;
                float width=Mathf.Min(140,panel.width*.43f),height=23;bool left=k==1||k==3;float dy=k==0?15:k==2?-31:k==3?-25:5;
                var label=new Rect(points[k].x+(left?-width-23:23),points[k].y+dy,width,height);
                label.x=Mathf.Clamp(label.x,panel.xMin,panel.xMax-width);label.y=Mathf.Clamp(label.y,panel.yMin,panel.yMax-height);
                for(int attempt=0;attempt<10;attempt++)
                {
                    bool collision=false;foreach(var other in occupied)if(label.Overlaps(other)){collision=true;break;}
                    if(!collision)break;float ny=label.y+height+4;if(ny+height>panel.yMax)ny=panel.yMin+attempt*(height+4);label.y=Mathf.Clamp(ny,panel.yMin,panel.yMax-height);
                }
                occupied.Add(label);var end=new Vector2(left?label.xMax:label.xMin,label.center.y);Line(points[k],end,colors[k]);Fill(label,new Color(.04f,.06f,.09f,.92f));Fill(new Rect(label.x,label.y,4,label.height),colors[k]);GUI.Label(label,camIndex%3==0?humanNames[k]:robotNames[k],textStyle);
            }
        }
    }
    void OnDestroy(){if(disk)DestroyImmediate(disk);}
}
